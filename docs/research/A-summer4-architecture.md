# A — summer4 architecture survey and its Rust mapping

Research track A for summer4rust. Source surveyed: summer4 `main` at tag `v0.3.0a6`
(2026-11-27), about 19 150 lines under `src/summer4/`. All file references are
repo-relative paths in summer4. Nothing here was built or run; the survey is from reading.

## Executive summary

1. summer4 is a host-side **compiler** (NumPy: taxonomy, joins, index arrays) feeding a
   JAX **vector field** that is a loop over flows of gathers, elementwise maths, and one fused
   scatter-add. Almost nothing about the model is dynamic at step time, so a Rust port can
   do all structure work once and run a flat, allocation-free program per RHS call.
2. **Recommended evaluation strategy: compile the expression trees to a flat,
   vector-granular tape** (SSA instructions over a statically planned f64 workspace). Use one
   run-stage tape (parameters to hoisted values and y0), one step-stage tape (RHS), and one
   post-stage tape (outputs). This keeps rustc out of the loop, so models can be defined at run
   time from Python. It avoids the spike's giant-function compile times, and it gives exact
   gradients through per-instruction VJP rules plus a discrete adjoint over the solver steps.
   Generating Rust code per model is a possible later, opt-in backend; it isn't the core design.
3. **Typed stages fit Rust well:** `Expr<S>` with phantom markers `Run`, `Step`, `Post` and a `Join`
   trait gives the stage lattice summer4 *plans* (step 43) but has not landed. On summer4 `main`
   the stage is still `Literal["run", "step"]` (`src/summer4/flows/stages.py:37`), and
   `OutputExpr` is still a second expression language (`src/summer4/results/outputset.py:81`).
   I recommend porting the **planned** unified design (post-stage nodes), not today's code.
4. Parity needs exact reproduction of:
   - compartment row order (`np.repeat` stratification) and edge order (`np.unique`-sorted joins);
   - diffrax Tsit5 with `PIDController(rtol=1e-6, atol=1e-9)`, `dt0 = dt`, and dense
     interpolation at save times;
   - save-time re-evaluation of flows at interpolated states;
   - likelihoods that average per time point by default (mean aggregation);
   - a log-likelihood of −1e30 for a failed solve.
5. The biggest break: every **Python-callable door** (`defer`, `Transform`, `prepare_fn`, custom
   FOI `kind`, `defer` over outputs) cannot run inside compiled Rust with gradients. It needs a
   Rust-side function registry (generic over the scalar type), a richer built-in operation set,
   or both. This needs your decision.
6. **Parity ladder:**
   - linear SIR (analytic);
   - guide SIR with force of infection (FOI);
   - predator–prey (`Reduce`, `FlowRef`);
   - age-stratified SIR with splits;
   - mixing with ageing;
   - the calibration SIR;
   - `benchmarks/tb_scale.py`: 160 compartments, 35 flows, about 150 outputs, time-varying
     mixing.
7. Parity is checked on five levels from a Python export (JSON plus npz): compiled structure,
   run stage, vector field, trajectory and outputs, then log-likelihood and its gradient.
8. Proposed workspace: the crates `taxonomy`, `expr`, `model` (flows, FOI, compile, tape), `solve`
   (behind an `OdeSystem` trait), `outputs` (save plans, OutputSet, targets, likelihoods),
   `derive`, the `summer4` facade, `py` (pyo3/maturin, JAX `custom_vjp` wrapper), and a dev-only
   `parity` crate.
9. Section 7 lists 14 open questions. The most consequential:
   - the Defer strategy;
   - whether Python users author models through a Rust-backed mirror API or by exporting from
     summer4;
   - whether gradient parity must match diffrax's adjoint, which may differentiate through the
     step-size controller.

---

## 0. State of the source (what "unified lazy idiom" means on `main`)

The user brief targets the unified lazy idiom: `RateOps` as the only expression type, stages
`Run <: Step <: Post`, `defer`, and output leaves as nodes. The roadmap
(`docs/dev/roadmap.md:301-323`) shows that this idiom has only partly landed:

| Roadmap step | Content | Status on `main` |
|---|---|---|
| 31–35 (Phase L) | likelihood scales as expressions, `np.*` and `defer` on outputs, `named`, `rate_children` fold | done |
| 40, 41 | `outputs[name] = <step expr>` (`SavedExpr`), `field_refs`/`Params()`/`StateArray()`/`Item`; `derived_fn`, `SaveFn`, `ComputedValue` **removed** | done (v0.3.0a6) |
| 36 | stage lattice `run < step < post` | **planned** |
| 37–38 | post-stage nodes `Saved`/`OutputRef`/`PostOp`; delete `OutputExpr` | **planned** |
| 39 | shared-node memo, `Item` | partly landed through step 41 |
| 42 | `custom_kind(fn, Param(...))` for FOI; initial-population callables | IP callables removed by clean-surface C2 (`src/summer4/flows/initial.py:408` `_CALLABLE_MSG`); FOI callable `kind` still present (`src/summer4/epi/infection.py:265`) |
| 43 | stage as a type parameter, `RateOps[Run \| Step \| Post]` | **planned** (go/no-go spike) |

The plan for steps 36–43 is in `plans/unified-lazy-idiom.plan.md` (steps 36–43, about lines
440–700). The type design is in that plan's "Type expressibility" section: covariant markers,
`Run <: Step <: Post`, and typed slots such as `rate=` as `RateOps[Step] | float`. This report maps
that **target** design. Where `main` differs, the report says so.

---

## 1. Module inventory

LOC is from `wc -l`. MVP relevance: **MVP** means needed for parity on the ladder in §5.
**Later** means useful after the MVP. **Out** means stays in Python or isn't applicable in Rust.

| Module | LOC | Purpose | MVP |
|---|---:|---|---|
| `__init__.py` | 200 | Re-exports; imports `_precision` first so float64 is on | reference for API surface |
| `_precision/__init__.py` | 15 | Turns on `jax_enable_x64` unless `JAX_ENABLE_X64` is set (`:14`) | MVP semantics: **f64 everywhere** |
| `_cpu_runtime.py`, `_devices/`, `runtime/` | 186 / 97 / 51 | XLA CPU runtime flags, host device count, `runtime_info()` | Out |
| `enums.py` | 18 | StrEnum coercion (`"linear"` → `InterpKind.LINEAR`) | trivial; serde in Rust |
| `properties.py` | 120 | `Property(name, traits)`, `Trait(property, name, code)`, `present()`/`absent()` | MVP |
| `selectors.py` | 134 | Kleene selector tree: `Trait`, `IsIn`, `Present`, `Absent`, `Everything`, `Nothing`, `And`, `Or`, `Not`, `Source`, `Dest` | MVP |
| `propertymap.py` | 451 | `PropertyMap`: `int16` code table, `stratify` (pure), `kleene`/`select`/`mask`, `partition`, `group_by`, `parent_row`, `history`, digest | MVP |
| `flows/types.py` | 127 | Declarations `TransitionFlow`, `ExitFlow`, `EntryFlow` | MVP |
| `flows/rates.py` | 1323 | Expression nodes (`Const`, `Time`, `FieldRef`/`Param`, `Params`, `StateArray`, `Item`, `FlowRef`, `UnaryOp`, `BinOp`, `Interp`, `GaussianPulse`, `Reduce`, `Capture`, `Defer`, `ArrayConst`, `TableInterp`, `Lookup`), adjustments, `field_refs`, `rate_children`, digests | MVP core |
| `flows/algebra.py` | 300 | Canonical op names, ufunc dispatch, `DENY_OPS` (comparisons refused), `apply_unary`/`apply_binary` | MVP (op set) |
| `flows/stages.py` | 188 | `rate_stage`, `build_hoist_table`, `Prepared`, `box_float_leaves`, `roots_of` | MVP (concepts); boxing and digests Out |
| `flows/join.py` | 782 | Identity join, free/bound/dest-only roles, `TraitChain`, `TraitMatrix`, static and dynamic splits, strict pairing | MVP |
| `flows/edges.py` | 375 | `EdgeMap`: doubled `@source`/`@dest` table for `Source`/`Dest` selectors, edge labels, `sum_by_edge` | MVP |
| `flows/actualize.py` | 552 | Declarations → `TransitionEdges`/`ExitEdges`/`EntryEdges` (index arrays, weights, scales, adjustment masks), `topo_sort` | MVP |
| `flows/fuse_reduce.py` | 426 | Compile-time rewrite of `Σ c_k·Reduce(where=sel_k)` into one weighted dot product | Later (performance only; agrees to rounding) |
| `flows/initial.py` | 497 | `InitialPopulation`, `Split`, `REMAINDER`, `InitPlan` (host masks, then a traced share product) | MVP |
| `flows/compiled.py` | 1795 | `GroupedRate`, `_eval_rate` interpreter, alignment, adjustments, dynamic split, `CompiledModel` (`prepare`/`observe`/`vector_field`/`run`), `FlowModel` builder, `euler` | MVP core |
| `jax/propertydata.py` | 252 | `PropertyData` (pmap plus array), `sum_by` by segment sum, `keep`/`where`, `product_map` | MVP (as Rust grouped arrays) |
| `jax/state.py` | 89 | `State` with ledgers (reserved; only compartments used) | Later |
| `timevarying.py` | 151 | `linear`/`sigmoidal`/`step`/`piecewise`/`gaussian_pulse` constructors | MVP |
| `data.py` | 250 | `Data`/`TableData` observed series, building `Interp`/`TableInterp` | MVP partial (`TableData.interp` used by tb_scale) |
| `time.py` | 441 | `Epoch`, `TimeAxis` (`weights_for`), calendar groupings, `RollingSpec` | MVP partial (numeric axis, `weights_for`, rolling); calendar Later |
| `solvers/base.py` | 154 | `SolveSpec` window, `default_max_steps`, `SolverBackend` protocol | MVP |
| `solvers/resolve.py` | 152 | Default solver (Tsit5 + PID, rtol 1e-6, atol 1e-9), names, `SUMMER4_SOLVER` | MVP (defaults) |
| `solvers/diffrax_backend.py` | 300 | `diffeqsolve` with one `SubSaveAt` per save group, `max_steps`, `throw=False`, stats | MVP (reimplement Tsit5/PID) |
| `solvers/euler_backend.py` | 295 | Fixed-step Euler, saves on an arithmetic subgrid, otherwise lerp | MVP |
| `results/plan.py` | 324 | Quantities `Compartments`/`FlowMass`/`GroupedOutput`/`SavedExpr`, `SaveRequest`, `SavePlan`, `flow_reads` | MVP |
| `results/eval.py` | 249 | `eval_quantity` against a `SaveContext`; `values_for` re-attaches maps | MVP |
| `results/groups.py` | 55 | Groups requests by save grid (one `SubSaveAt` each) | MVP |
| `results/output.py` | 931 | `Output` (times, values, dims) and post ops: `select`, `sum_by`, `at`/`at_times`, `rolling`, `cumsum`, `cumulative_integral`, `midpoint`, `integrate(_intervals)`, `resample`, pandas | MVP partial (calendar and pandas Later) |
| `results/outputset.py` | 957 | `OutputSet`: named-output DAG (`OutputExpr`), summer2-style requests, `plan`, `evaluate` | MVP (as the planned post-stage design) |
| `results/result.py` | 459 | `Result`, `SolverInfo` (`ok`, codes, step counts) | MVP partial |
| `results/targets.py` | 294 | `Target`, `TargetSet` (`at_times` alignment, reduce, `log_likelihood`) | MVP |
| `epi/infection.py` | 507 | `ForceOfInfection` node (frequency/density/generalised, infectiousness weights and normalisation, mixing) | MVP |
| `epi/mixing.py` | 164 | `MixingMatrix` (static or expression, row normalisation, reciprocity check) | MVP |
| `epi/calibration/likelihoods.py` | 203 | `Normal`, `Poisson`, `NegativeBinomial` (numpyro NB2), mean/sum aggregate, `resolve_scale` | MVP |
| `epi/calibration/priors.py` | 342 | Prior dataclasses → numpyro distributions, `icdf`, `bounds` | Later (stay in numpyro for the MVP) |
| `epi/calibration/model.py` | 645 | `BayesianModel`: priors → run → outputs → targets; failure gives −1e30 | MVP semantics only (the Python wrapper reproduces it) |
| `epi/calibration/posterior*.py` | 825 | Posterior protocol, posterior runs and scenarios | Later/Out |
| `epi/calibration/workflow/*` | 3 069 | Designs, multi-start optimisation, CMA-ES, NUTS tuning, warmup, MCMC | Out (stays in Python and calls the Rust model) |

About 9 500 LOC is MVP-relevant; calibration workflow, runtime, and pandas/calendar code is not.

---

## 2. Pipeline and data flow

### 2.1 Stages at a glance

| Stage | When | summer4 code | Produces |
|---|---|---|---|
| **Build** (host, NumPy) | `FlowModel.compile()` | `src/summer4/flows/compiled.py:1631` | `CompiledModel`: pmap, topo-ordered `FlowEdges`, `EdgeMap`s, hoist table, `InitPlan`, capture metadata, digest |
| **Run** (traced, once per `run`) | `CompiledModel.prepare` | `src/summer4/flows/compiled.py:971` | `Prepared(params, hoisted)` (every run-stage non-leaf subtree evaluated once); y0 from `InitPlan.evaluate` (`src/summer4/flows/initial.py:240`) |
| **Step** (traced, every RHS call) | `CompiledModel.observe` / `vector_field` | `src/summer4/flows/compiled.py:1067`, `:1234` | dy, per-flow edge masses, captures; also a `SaveContext` for saves |
| **Save** (step stage, at save times) | `DiffraxSaveFn` / Euler `snapshot` | `src/summer4/solvers/diffrax_backend.py:102`, `src/summer4/solvers/euler_backend.py:69` | one array per `SaveRequest` per save time |
| **Post** (after the solve) | `assemble_result`, `OutputSet.evaluate`, `TargetSet.log_likelihood` | `src/summer4/flows/compiled.py:1483`, `src/summer4/results/outputset.py:816`, `src/summer4/results/targets.py:249` | `Output`s, named outputs, scalar log-likelihood |

### 2.2 Build time (`FlowModel.compile`)

1. **Taxonomy.** `PropertyMap.stratify` (`src/summer4/propertymap.py:209`) repeats each matched
   row `k` times in place (`np.repeat`) and appends a column. The new property varies fastest
   inside each parent row. `parent_row` records the parent. A Rust port must reproduce this
   ordering exactly, because every index array depends on it. Selectors are evaluated by a
   `match` to `int8` Kleene arrays (`src/summer4/propertymap.py:392`): true 1, unknown 0
   (property absent), false −1; `And` is min, `Or` is max, `Not` is negation. `select` keeps
   only true.
2. **Initial population** (`InitialPopulation.compile` → `InitPlan`). It builds the host matrices
   `member[E, N]` and `free[E, m]`, the per-property codes, and the split row sets. Base values
   and weights must be run stage (`src/summer4/flows/initial.py:293`).
3. **Actualize every flow** (`src/summer4/flows/actualize.py:438`):
   - **Transition.** `join_with_pairing` (`src/summer4/flows/join.py:737`) calls `identity_join`
     (`:412`). It pairs source and destination compartments that agree on every **free**
     property: a property present on both sides and not bound by a `Trait`/`IsIn` in either
     selector.
     - Destination-only properties share the flow by equal split or by static `split=`
       weights (`_group_weights`, `:258`).
     - `TraitChain` and `TraitMatrix` become one identity join per pair. Their numeric rates go
       into per-edge `scale`; expression rates become `Multiply` adjustments at precedence −1
       (`src/summer4/flows/actualize.py` `_chain_rate_adjustments`).
     - Edge order comes from `np.unique(..., axis=0)` and a stable argsort
       (`src/summer4/flows/join.py:357`). Reproduce it, or compare edges as sorted sets.
     - Strict pairing rejects leftover movement.
   - **Exit.** The edges are the source indices, with weight 1.
   - **Entry.** The edges are the destination indices with split weights. If the rate is
     grouped (`FlowRef.sum_by(p)`, `Reduce(group_by=p)`), the weights are normalised within each
     trait of `p` (`_sum_over_property_name`, `src/summer4/flows/actualize.py:331`). This
     property is inferred from the expression's structure.
   - **Adjustments.** They are stable-sorted by `(level, declaration index)`: Overwrite 0,
     Multiply 1, Transform 2, or an explicit `precedence` (`src/summer4/flows/rates.py:810`).
     Each `where` is bound to a boolean edge mask through the `EdgeMap`, with source polarity by
     default (destination polarity for entry flows, and for properties the flow's split
     introduces) (`src/summer4/flows/actualize.py:293`). Overlapping same-level `Overwrite`s
     are an error.
   - **Dynamic split.** When split proportions are expressions, this records per-edge trait
     codes, renormalisation groups and singleton flags (`DynamicSplit`,
     `src/summer4/flows/join.py:39`).
4. **Topological order.** `topo_sort` (`src/summer4/flows/actualize.py:534`) orders flows by
   their `FlowRef` dependencies (Kahn's algorithm, ties broken by **name**). A cycle is a
   `ValueError`.
5. **Fuse reductions** (`src/summer4/flows/fuse_reduce.py:397`, optional): weighted sums of
   scalar `Reduce` terms become a `WeightedReduce` dot product.
6. **Hoist table** (`src/summer4/flows/stages.py:121`). This walks every flow rate, every
   `Multiply`/`Overwrite` value, `Transform` argument and split root. It slots every run-stage
   **non-leaf** subtree, and the breakpoint and value stacks of an `Interp` separately. It doesn't
   descend into `Capture`. It does descend into `Lookup` tables, so a parameter-built stack is
   built once.
7. **Digest.** A blake2b hash of the pmap, flows, rate bytes, `prepare_fn` key, hoist and fuse
   flags, and init plan (`src/summer4/flows/compiled.py:888`). It exists only because
   `CompiledModel` is a static argument to `jax.jit`. Rust doesn't need it, except as a cache
   key (§4).

### 2.3 Run time (`prepare`)

- `prepare_fn(params)` runs if one is given; then Python floats are boxed into arrays (a JAX
  cache detail).
- Each hoist entry is evaluated with `t = None` and `y = None`. A per-call memo is keyed by
  `id(node)`.
- y0 comes from `InitPlan.evaluate`: a per-property share vector `s_P`, a product over free
  properties, then `y = Σ_e v_e · W[e]/ΣW[e]`. The base values `v_e` are evaluated expressions.

### 2.4 Step time: what the vector field computes

`observe(t, y, prepared)` (`src/summer4/flows/compiled.py:1067`) does the following. For each
flow, in topological order:

1. **Rate.** `_eval_rate` (`:284`) checks the hoist slot first, then the per-call memo
   (`id(node)`), then the node `match` (`:333`). The node kinds:
   - `Const` and `ArrayConst` are literals. `Time` is `t`. `FieldRef` is a path lookup in the
     parameters. `Params` is the whole parameter object. `StateArray` is `y`.
   - `FlowRef` reads the already-computed masses of the named flow. It can sum them, or
     segment-sum them by a property's trait codes on the producer's gather side (`_sum_mass_over`,
     `:191`).
   - `Reduce(where)` is `Σ y[select(where)]`. `Reduce(p, where)` sums `y`, kept where `where`
     holds, into one value per trait of `p` (a `GroupedRate`).
   - `BinOp` and `UnaryOp` apply `jnp` ops by canonical name (`src/summer4/flows/algebra.py:72-92`).
   - `Interp` uses linear `jnp.interp` (clamped), a right-continuous step via
     `searchsorted(..., "right")`, or a normalised logistic blend ("sigmoidal", `:222`).
   - `TableInterp` interpolates a (T, K) table into a `GroupedRate`. `Lookup` gathers row
     `clip(trunc(index), 0, n-1)`. `GaussianPulse` is a Gaussian.
   - `Capture` stores a grouped value by name. `Defer` calls a Python function on its evaluated
     arguments. `ForceOfInfection` is a registered evaluator (`src/summer4/epi/infection.py:422`).
2. **Align** the value to the flow's edges (`_align_rate`, `:584`). The gather side is the
   source for transition and exit flows, and the destination for entry flows. The value's
   **runtime shape** decides how:
   - a `GroupedRate` is gathered by each edge's group code;
   - a K×K array matching a `TraitMatrix` property is indexed `[dest_code, src_code]`;
   - a scalar is broadcast;
   - a last axis equal to `pmap.size` is gathered by compartment;
   - a last axis equal to `n_edges` is used as it is;
   - anything else is an error.
3. `rate *= scale`. Then each adjustment in canonical order, with masks:
   `prev = where(mask, new, prev)`, where `new` is `value`, `prev·value` or `fn(prev, *args)`
   (`:667`).
4. **Weight.** This is the static per-edge weight, or the dynamic split: multiply by the
   destination trait's proportion, renormalise within the group, with a double-`where` so the
   gradient is finite (`:728`).
5. **Mass.**
   - Entry: `rate·w`.
   - Exit and transition: `(absolute ? rate : rate·y[src])·w`.

   The masses are stored in `flow_values[name]`; they are the "flow outputs".
6. **dy.** This is −mass at `src` and +mass at `dest`, gathered into **one** scatter-add over the
   concatenated index arrays (`_fuse_scatter_add`, `:778`). Source gathers stay per flow.

**FOI** (`src/summer4/epi/infection.py:422`):
- Compartment weights are `w_c = Π` over the infectiousness pairs whose selector matches `c`
  (`jnp.where` on masks).
- `I_g = Σ_{c ∈ infectious} w_c y_c`, grouped by `group_by` (or one total). `N_g` sums the
  `denominator` selector (or every compartment).
- `normalize_infectiousness` optionally rescales the pool (population-weighted or unweighted
  mean).
- The shedding depends on the kind: frequency is `I/N`, density is `I`, generalised is
  `I/N^exponent`, and a custom callable is also allowed.
- With mixing, `shedding = M @ shedding`. `M` is row-normalised once at construction for a static
  matrix, and on every evaluation for an expression matrix (`src/summer4/epi/mixing.py:92`).
- The result is `contact_rate · shedding`. It is a `GroupedRate` over `group_by`, or a scalar for
  whole-population mixing. It is also captured under the FOI's name.

So the step program is entirely **gathers, segment sums, elementwise maths, small mat-vecs and one
scatter-add**, over constant index arrays built on the host. There is no data-dependent control
flow except `Interp` searches and `Lookup` indices.

### 2.5 Solve, saves and default settings (parity-critical)

| Setting | summer4 value | Source |
|---|---|---|
| Default solver | `Diffrax(diffrax.Tsit5(), stepsize_controller=PIDController(rtol=1e-6, atol=1e-9))` | `src/summer4/solvers/resolve.py:16-17`, `:26` |
| Named solver with only one tolerance given | `PIDController(rtol=1e-3 or given, atol=1e-6 or given)` | `src/summer4/solvers/resolve.py:87` |
| `solver="heun"/"tsit5"/"dopri5"` with no tolerances | **`ConstantStepSize()`** (fixed step `dt`) | `src/summer4/solvers/diffrax_backend.py:217-219` |
| PID internals (diffrax 0.7, the version pinned in `pixi.toml:17`) | diffrax defaults: pcoeff 0, icoeff 1, dcoeff 0 (an I-controller), safety 0.9, factormin 0.2, factormax 10, RMS norm, no `jump_ts`, no `dtmax` | the spike's `solver.rs` header reproduced these and matched; confirm by exporting the controller's fields |
| First step | `dt0 = dt` (the user's `dt` is always required) | `src/summer4/solvers/diffrax_backend.py:246` |
| Window | exactly one of `t1`/`steps`; `steps = round((t1-t0)/dt)`; integration end extended to the last save time | `src/summer4/solvers/base.py:47-65`; `diffrax_backend.py:228` |
| Default save grid | `t0 + dt·k`, k = 0..steps, unless `SavePlan.ts` or a per-request `ts` is set | `src/summer4/solvers/base.py` `default_ts` |
| Save mechanism | one `SubSaveAt(ts, fn)` per distinct grid. `fn` re-runs `observe` at `(t, y(t))`, with `y(t)` from **Tsit5's dense interpolant**, so a saved flow mass is the instantaneous rate at the interpolated state | `src/summer4/solvers/diffrax_backend.py:102`, `:210` |
| `max_steps` | `max(4096, ceil(span/dt)·64)` | `src/summer4/solvers/base.py:16-19` |
| Failure | `throw=False`; failure shows in `SolverInfo.ok`; diffrax fills later saves with `inf` | `diffrax_backend.py` |
| Adjoint | diffrax default `RecursiveCheckpointAdjoint` (discretise-then-optimise); `BacksolveAdjoint` unsupported | `diffrax_backend.py:146-153` |
| Euler | `y += dt·f(t, y)`; saves on an arithmetic subgrid of the step grid by snapshot, otherwise by integrating and then lerping and observing | `src/summer4/solvers/euler_backend.py:69`, `:139` |
| Precision | float64 | `src/summer4/_precision/__init__.py:14` |

### 2.6 Post-solve, outputs and likelihood

- `assemble_result` wraps each saved array as an `Output(times, values, dims)`
  (`src/summer4/flows/compiled.py:1483`).
- `OutputSet.evaluate` walks the named DAG in topological order (`src/summer4/results/outputset.py:816`).
  - Its leaves are quantities.
  - Its interior nodes are arithmetic, `np.*` ufuncs, the post ops (`select`, `sum_by`,
    `rolling`, `cumsum`, `cumulative_integral`, `midpoint`, `integrate_intervals`, `integrate`,
    `at`, `at_times`), and `defer` over outputs.
  - Parameter-only subtrees are evaluated by `eval_closed` (`src/summer4/flows/compiled.py:482`).
  - Step-stage subtrees assigned to an output are lifted into `SavedExpr` saves.
- `TargetSet.log_likelihood` (`src/summer4/results/targets.py:249`) does the following for each
  target:
  - takes `output.at_times(target.times)` (linear interpolation on the save grid), then an
    optional `reduce` of sum or mean over the non-time axes;
  - computes `likelihood.log_prob(obs, pred, params)`.
  - The likelihoods are numpyro `Normal(pred, sd)`, `Poisson(pred)` and
    `NegativeBinomial2(pred, concentration)`.
  - Per-observation terms are **averaged by default** (`aggregate="mean"`,
    `src/summer4/epi/calibration/likelihoods.py:84-170`).
  - Scales may be a float, a `Prior` name, or a run-stage expression (`resolve_scale`, `:47`).
- `BayesianModel.log_likelihood` (`src/summer4/epi/calibration/model.py:257-283`) does the
  following:
  - merges draws into the fixed parameters;
  - runs the model with a plan built from targets and outputs;
  - scores the targets;
  - replaces the result with **−1e30** when `solver.ok` is false, and maps NaN or ±inf to −1e30.
  - numpyro samples the priors and calls `factor("likelihood", ll)`.

---

## 3. Core concepts and a proposed Rust representation

### 3.1 Taxonomy

```rust
pub struct Property(Arc<PropertyInner>);            // name: Arc<str>, traits: Box<[Arc<str>]>, index: HashMap
pub struct Trait { prop: Arc<str>, name: Arc<str>, code: u16 }

pub enum Selector {                                  // compartment selectors
    Trait(Trait), IsIn { prop: Arc<str>, codes: SmallVec<[u16; 4]> },
    Present(Arc<str>), Absent(Arc<str>), Everything, Nothing,
    And(Box<Selector>, Box<Selector>), Or(..), Not(Box<Selector>),
}
pub enum EdgeSelector { Source(Selector), Dest(Selector), And(..), Or(..), Not(..) } // see break B7
#[repr(i8)] pub enum Kleene { False = -1, Unknown = 0, True = 1 }

pub struct PropertyMap {                             // immutable, shared as Arc
    properties: Vec<Property>,
    codes: Box<[i16]>,                               // n × p, row-major, -1 = absent
    parent_row: Option<Box<[u32]>>,
    history: Vec<Stratification>,
    cache: Mutex<HashMap<Selector, Arc<[Kleene]>>>,  // optional query cache
}
```

- `BitAnd`/`BitOr`/`Not` give `&`, `|` and `!`.
- `stratify(&self, prop, where_) -> Result<PropertyMap>` must reproduce `np.repeat` ordering.
- Selectors resolve at **model compile time** into `Box<[u32]>` index arrays, as in summer4.
- Resolving them at *Rust* compile time would need properties to be Rust types (break B9);
  I don't recommend that for the core.

### 3.2 Flows and the compiled model

```rust
pub enum Flow {
    Transition { name, source: Selector, dest: Selector, rate: Expr<Step>,
                 pairing: Option<Pairing>, split: Option<Split>, absolute: bool, adjust: Vec<Adjustment> },
    Exit  { name, source: Selector, rate: Expr<Step>, absolute: bool, adjust: Vec<Adjustment> },
    Entry { name, dest: Selector, rate: Expr<Step>, split: Option<Split>, adjust: Vec<Adjustment> },
}
pub enum Pairing { Chain(TraitChain), Matrix(TraitMatrix) }
pub enum Adjustment {
    Multiply  { value: Expr<Step>, where_: Option<EdgeOrCompSelector>, precedence: Option<i32> },
    Overwrite { value: Expr<Step>, where_: .., precedence: .. },
    Transform { f: Arc<dyn TransformFn>, args: Vec<Expr<Step>>, where_: .., precedence: .. },
}

pub struct FlowModel { pmap: Arc<PropertyMap>, flows: IndexMap<String, Flow>, init: Option<InitialPopulation> }
impl FlowModel {
    pub fn add_flow(&mut self, f: Flow) -> Result<FlowHandle>;      // FlowHandle → FlowRef nodes
    pub fn stratify(&mut self, p: Property, where_: Option<Selector>) -> Result<()>;
    pub fn compile(&self, opts: CompileOptions) -> Result<CompiledModel, CompileError>;
}

pub struct CompiledModel {           // immutable, Send + Sync, cheap to share across threads
    pmap: Arc<PropertyMap>,
    params: ParamLayout,             // path → (offset, shape) in the flat parameter vector
    flows: Box<[CompiledFlow]>,      // topo order; index arrays, weight, scale, masks, kind
    run: Tape<RunStage>,             // params → hoisted slots, y0
    step: Tape<StepStage>,           // (t, y, hoisted) → dy, flow masses, captures
    captures: Box<[CaptureMeta]>,
    layout: WorkspaceLayout,         // static memory plan for every slot
}
```

- `IndexMap` keeps declaration order deterministic, as Python dicts do.
- The builder is mutable (`&mut self`). The compiled model is immutable, which matches the
  summer4 ethos ("stratification is a pure function"; `CompiledModel` is frozen).

### 3.3 Expression tree and stages

```rust
pub struct Expr<S: Stage> { node: Arc<Node>, _s: PhantomData<S> }

pub enum Node {
    // run-stage leaves
    Const(f64), ArrayConst(Arc<NdArray>), Param(ParamPath), Params,
    // step-stage leaves
    Time, StateArray, FlowRef { flow: FlowId, reduce: FlowReduce }, Reduce { group_by: Option<Property>, where_: Option<Selector> },
    // interior (stage = join of children)
    Unary { op: UnaryOp, arg: Arc<Node> }, Binary { op: BinaryOp, l: Arc<Node>, r: Arc<Node> },
    Interp { kind, breakpoints: Vec<Arc<Node>>, values: Vec<Arc<Node>>, arg: Arc<Node>, sharpness: f64 },
    TableInterp { kind, times: Arc<[f64]>, values: Arc<NdArray>, over: Property, arg: Arc<Node>, sharpness: f64 },
    Lookup { table: Arc<Node>, index: Arc<Node>, clamp: bool },
    GaussianPulse { arg, centre, width, height }, Item { arg: Arc<Node>, key: ItemKey },
    Capture { name: Arc<str>, inner: Arc<Node> }, Defer { f: DeferRef, args: Vec<Arc<Node>> },
    Foi(Box<ForceOfInfection>),
    // post-stage (the planned steps 37–38 design)
    Saved(Quantity), OutputRef(Arc<str>), PostOp { op: PostOp, arg: Arc<Node> },
    Custom(Arc<dyn CustomNode>),
}

pub trait Stage: sealed::Sealed { const KIND: StageKind; }
pub struct Run; pub struct Step; pub struct Post;
pub trait Join<B: Stage>: Stage { type Out: Stage; }   // Run⊔Run=Run, Run⊔Step=Step, *⊔Post=Post …
impl<A: Join<B>, B: Stage> Add<Expr<B>> for Expr<A> { type Output = Expr<A::Out>; … }
impl From<Expr<Run>> for Expr<Step> { … }               // explicit upcasts: Rust has no struct variance
impl From<Expr<Step>> for Expr<Post> { … }
```

**Slots declare their stage:**
- a flow `rate` is `impl Into<Expr<Step>>`;
- initial-population values and likelihood `sd`/`dispersion` are `impl Into<Expr<Run>>`;
- `OutputSet::set` takes `impl Into<Expr<Post>>`.

**Consequences.**
- `Time()` in an initial population and a post-stage output in a rate become rustc errors.
  That is step 43's goal, reached without mypy.
- `f64` implements `Into<Expr<Run>>`.
- `Node` stays untyped, so the Python bindings and the export loader build trees dynamically
  and keep summer4's **runtime** `rate_stage` checks.
- `Defer` needs a variadic join over its arguments. A small macro (`defer!(f; a, b, c)`) or tuple
  impls up to arity 8 can compute it.
- Shared sub-expressions are the same `Arc<Node>`. The tape compiler also hash-conses
  structurally equal subtrees. That is stronger than summer4's identity-keyed memo
  (`src/summer4/flows/compiled.py:300-318`) and safe, because nodes are pure.

**Value kinds** (break B5) are computed at compile time for every node:
`Scalar | Grouped(Vec<Property>) | PerCompartment | PerEdge(FlowId) | PairMatrix(Property) | Array(shape)`.
This replaces summer4's runtime shape sniffing in `_align_rate`, where a last axis of
`pmap.size` wins over `n_edges` when the two are equal (`src/summer4/flows/compiled.py:613-617`).

### 3.4 Parameters

summer4 parameters are a pytree, usually `{str: float | array}`, read by `FieldRef` paths
(`src/summer4/flows/rates.py:222`; `_lookup_path` at `:1178`). For Rust:

- **Build time.** Collect every path (summer4's `_field_paths`) into a `ParamLayout`: name or path
  → `(offset, shape)` in one flat `&[f64]`. Array parameters, such as tb_scale's
  `mixing: (186, 8, 8)`, are contiguous ranges.
- **Run time.** The parameters are `&[f64]`, which is ideal for AD (the gradient is a flat
  vector) and for the numpyro bridge. Python dicts map onto them through the layout, with a
  `Result` error for missing or extra names (break B1).
- **Optional typed access:** `#[derive(Params)] struct P { beta: f64, mixing: Array3<f64> }`
  generates `P::beta() -> Expr<Run>` and layout checks. That is summer4's
  `field_refs(Params(), Schema)` (`src/summer4/flows/rates.py:879`), with names checked by rustc.

### 3.5 Time-varying values

- `Interp` (linear, step, sigmoidal), `TableInterp`, `Lookup` and `GaussianPulse` become built-in
  instructions with exact summer4 semantics:
  - clamping outside the knot range;
  - step means `values[searchsorted_right(bps, x)]` with `len(values) = len(bps) + 1`
    (`src/summer4/timevarying.py:102`);
  - sigmoidal uses `_norm_sigmoid` (`src/summer4/flows/compiled.py:222`);
  - `Lookup` truncates the index toward zero, then clamps it.
- Hoisting the knot stacks separately (`breakpoints`/`values` slots) falls out of the stage split:
  each knot vector is a run-tape slot.

### 3.6 Mixing and force of infection

`ForceOfInfection` compiles to a fixed **macro-instruction sequence**. Its precomputed host data
are:
- the group ids per compartment (`group_ids`, `src/summer4/jax/propertydata.py:31`);
- the infectious and denominator masks;
- the infectiousness `(mask, slot)` pairs;
- the static row-normalised matrix, or a matrix slot normalised in the tape.

Its run-time steps are:
1. `w = Π where(mask_k, value_k, 1)`;
2. two segment sums;
3. optional normalisation;
4. the kind op;
5. a K×K mat-vec;
6. a contact-rate multiply;
7. a group-code gather in alignment.

`MixingMatrix.check_reciprocal` is a `jax.debug.callback`. In Rust it becomes an optional
host-side check on the evaluated matrix.

### 3.7 Outputs

```rust
pub enum Quantity {
    Compartments { where_: Option<Selector>, group_by: Option<Property> },
    FlowMass { flows: SmallVec<[FlowId; 1]>, where_: Option<EdgeSelector>, group_by: Option<(Property, Side)> },
    Grouped(Arc<str>),                       // a Capture
    SavedExpr { expr: Expr<Step>, over: Option<Property> },
}
pub struct SavePlan { requests: IndexMap<String, SaveRequest>, ts: Option<Arc<[f64]>>, dense: bool, solver_stats: bool }
pub struct Output { times: Arc<[f64]>, values: ArrayD<f64>, dims: SmallVec<[Dim; 3]>, map: Option<Arc<PropertyMap>> }
pub struct OutputSet { exprs: IndexMap<String, (Expr<Post>, bool /*keep*/)> }
```

- Saves are evaluated by a save tape at each save time.
- `OutputSet` compiles to a **post tape** over `Output` arrays. The post ops (`cumsum`, `rolling`,
  `midpoint`, `integrate_intervals`, `at_times`, `sum_by`, `select`) are linear maps or segment
  sums, with simple VJPs.
- summer2-style requests (`compartments`, `flow`, `aggregate`, `cumulative_integral`, `fan_out`,
  `naming=`; `src/summer4/results/outputset.py:524-747`) are pure sugar in the builder.

### 3.8 Initial population

`InitialPopulation { base: Vec<(Selector, Expr<Run>)>, splits: Vec<Split> }` compiles to an
`InitPlan` with the same host arrays (`member`, `free`, `prop_codes`, `prop_carries`, split rows).
Its evaluation is part of the **run tape**, so y0 is differentiable with respect to parameters
(for example `Param("pop") - Param("seed")` in tb_scale).

### 3.9 Priors and likelihoods

- `enum Likelihood { Normal { sd: Scale, agg }, Poisson { agg }, NegBinomial2 { dispersion: Scale, agg } }`.
- `enum Scale { Fixed(f64), Prior(Arc<str>), Expr(Expr<Run>) }`.
- `enum Aggregate { Mean, Sum }`, with **Mean the default**.
- Log densities must match numpyro bit for bit in formula. NB2 uses lgamma; the `statrs`/`libm`
  `ln_gamma` digamma is needed for the gradient.
- Priors (`src/summer4/epi/calibration/priors.py`) stay in numpyro for the MVP. Rust supplies
  `log_likelihood(params) -> (f64, grad)`.

### 3.10 How the compiled model is evaluated: four strategies

| Strategy | Per-step speed | Model compile time | Autodiff | Python-defined models | Spike lesson (giant functions) | Effort |
|---|---|---|---|---|---|---|
| **(a) Tree-walking interpreter** over `Arc<Node>` | Poor to fair: pointer chasing, dynamic shape checks, temporaries unless arena-backed | ~0 | Possible (recursive VJP, or a generic scalar) | Yes | No issue | Low |
| **(b) Flattened vector-granular tape** (SSA instructions over a planned workspace; run, step and post tapes) | Good. One dispatch per *node or flow*, not per element; no allocation; CSE; hoisting is just the stage split; kernels autovectorise (`wide` where useful) | Milliseconds | **Per-instruction VJP rules** (about 30 kinds) give exact reverse mode; the interpreter generic over `Scalar` gives forward mode and duals | Yes, built at run time from Python or JSON | No issue: no rustc per model | Medium |
| **(c) Closure compilation** (`Box<dyn Fn>` tree) | Fair to good | Milliseconds | Awkward (needs a second closure tree for VJP) | Yes | No issue | Medium |
| **(d) Rust codegen** (`build.rs`/proc-macro from serialised IR, or the spike's jaxpr emitter) | Best for tiny models (unrolled constant-index gathers) | Seconds to **minutes**; the spike saw over 25 min for one 100k-statement function even at opt-level 1 | Needs Enzyme (the spike found it buggy: state leaking, NaNs) or emitted VJP code | Needs a toolchain at model-definition time or prebuilt per-model wheels, which conflicts with "no JIT" for Python users | High risk unless chunked per flow | High; every new model needed new emitter features in the spike |

**Recommendation: (b).** Instruction set sketch (each instruction carries slot ids; shapes fixed
at compile time):

- `Unary{op}` / `Binary{op, bcast}` (scalar, scalar ⊗ vector, vector ⊗ vector, with the
  broadcast resolved at compile time);
- `Gather{idx}`, `ScatterAdd{idx}`, `SegmentSum{ids, n}`, `Sum`, `Dot{weights}`, `MatVec{k}`;
- `Interp{kind}`, `TableInterp`, `Lookup{clamp, row_len}`;
- `MaskSelect{mask}` (adjustments) and `DynSplit{…}`;
- `FlowMass{src_idx, scale, weight, absolute}` (fused rate·scale·y[src]·w);
- `Foi{…}` (macro instruction);
- `Defer{fn_id}`, `Custom{id}`.

The step tape's length is O(number of flows plus expression nodes), not O(number of edges). For
tb_scale that is roughly 150–300 instructions per RHS call. Each RHS call is then dominated by
about 790-edge gathers and segment sums, which is where memory bandwidth, not dispatch, decides
speed.

**SIMD reality check.** On Apple Silicon, NEON gives f64×2. `wide::f64x4` is two NEON ops, so
the win inside one trajectory is at most about 2× on elementwise kernels; gathers and scatters
don't vectorise. The larger SIMD lever is **lanes across evaluations**: make the tape generic over
a lane type, such as `f64x4` or a dual with N tangents. It can then evaluate several parameter
draws (fixed-step Euler) or several Jacobian columns (forward mode) in lockstep with identical
index arrays. Adaptive Tsit5 trajectories have per-lane step sizes and can't run in lockstep
without changing the numerics, which would break parity.

**Codegen as a later opt-in.** Generated code could have the same tape IR emitted as Rust, one
function per flow plus a driver (never one giant function). That would serve Rust-native projects
with a fixed, hot, small model (tb_acf-like, where the spike measured about 10× over JAX). It
shares the parity harness.

### 3.11 What the representation implies for autodiff

The gradient path is:
1. flat parameters;
2. the run tape (hoisted values and y0);
3. the solver (step tape × steps × stages);
4. saves (step tape plus save gathers at interpolated y);
5. the post tape;
6. `at_times` lerp;
7. the likelihood.

- **Reverse mode (primary).**
  - Each instruction has a hand-written VJP. The tape order gives the reverse sweep.
  - The solver runs a **discrete adjoint over accepted steps**: store y_n, h_n and the stages;
    recompute instruction intermediates in the VJP. The spike found recomputing faster than
    reading stored intermediates back.
  - This is the natural partner of the tape and needs no external AD library. Another track
    compares AD crates; the tape design doesn't preclude one.
- **Forward mode.** Making the interpreter generic over `S: Scalar` (f64, `Dual<f64, N>`) gives
  JVPs and Jacobian columns. Uses:
  - implicit or stabilised solvers for stiff models such as Kiribati, where the spike measured a
    Jacobian about 22% dense;
  - Hessians by forward-over-reverse (`laplace_metric`).
- **Symbolic differentiation of the rate tree** is feasible for the elementwise nodes. It is
  awkward for `Interp` knots, `Lookup` indices and `floor` (the derivative is zero almost
  everywhere), and impossible for `Defer` without user help. Recommendation: use the expression
  tree *symbolically* only for the **sparsity pattern** of ∂f/∂y, which is known at compile time:
  flows touch src and dest, while `Reduce`, FOI and `FlowRef` couple whole sets. Use that pattern
  for colouring Jacobian JVPs. Compute the values with instruction-level rules.
- **`Defer` and custom nodes** need derivative information from the author. The cheapest
  contract: implement the function once, generic over `Scalar`. Then forward mode is free, and the
  VJP is obtained from a dual-number Jacobian of width equal to the arity, which is usually two
  to five scalar arguments.
- **Parity caveat.** diffrax's `RecursiveCheckpointAdjoint` differentiates through `diffeqsolve`
  as written, which may include the PID controller's dependence of `h` on `y`. The spike's adjoint
  treated accepted step sizes as constants. That matches the forward solve exactly but may differ
  from JAX's gradient at the 1e-6 level. To be confirmed with the AD track (open question Q8).

---

## 4. API-break candidates (for decision)

| # | summer4 behaviour | Proposed Rust behaviour | Benefit | Cost | Recommendation |
|---|---|---|---|---|---|
| B1 | Parameters are a free-form pytree; `Param("beta")` is a string path; a missing name is a `KeyError` at trace time | `ParamLayout` resolved at compile time; flat `&[f64]` at run time; optional `#[derive(Params)]` typed struct; missing or extra names give a `Result` error at bind time | Typo-proof (derive), AD-friendly flat gradient, zero-cost lookup | Nested NamedTuple params need a flattening convention | **Adopt**; keep `Param("x")` as the dynamic form |
| B2 | Open operation set: any `jnp` function name through NumPy ufunc dispatch (`src/summer4/flows/algebra.py:120-150`) | Closed `UnaryOp`/`BinaryOp` enums (neg, exp, log, abs, tanh, sqrt, floor, sin, cos, …; add, sub, mul, div, pow, max, min), extendable by a `Custom` node | Exhaustive `match`, a VJP per op, no string dispatch | An op summer4 accepts but Rust lacks fails at load time | **Adopt**; the export loader errors on unknown ops, and the list grows on demand |
| B3 | Python callables run inside the traced program: `defer(f)`, `Transform(fn)`, `prepare_fn`, FOI `kind=callable`, `defer` over outputs | Rust trait objects in a **named registry**: `DeferFn` with `eval` plus `vjp`, or one implementation generic over `Scalar`. From Python: none in the MVP, or a slow callback with no gradient | Compiled speed and exact gradients | **Python-authored `defer` models don't port automatically**; guide 03's `lockdown_rate` and `season` would need Rust implementations | **Decide (Q3)**; recommend a registry plus a wider built-in op set (B4) |
| B4 | Comparisons and masks are refused in rates (`DENY_OPS`, `src/summer4/flows/algebra.py:53`); `jnp.where` reachable only through `defer` | Add `Where(cond, a, b)` and comparison nodes in rates | Removes the most common reason for `defer` (lockdowns, thresholds) | Breaks summer4's rule that masks belong to `Selector` | **Discuss**; at least a `Where` node with an explicit name |
| B5 | Value alignment by **runtime shape** (`_align_rate`); ambiguous when `pmap.size == n_edges` | Every node's value kind (scalar, grouped, per compartment, per edge, pair matrix) inferred at compile time | Errors at compile, ambiguity removed | A `Defer` must declare its output kind | **Adopt** |
| B6 | Stage typing is runtime only on `main` (`Literal["run", "step"]`); step 43 is planned | `Expr<S>` with sealed phantom markers and `Join`; dynamic checks kept for Python-built trees | rustc rejects stage errors | Explicit `.into()` upcasts; a macro for variadic `defer` | **Adopt** (ahead of summer4) |
| B7 | `Source`/`Dest` are in the same `Selector` union and raise at runtime on a compartment map (`src/summer4/selectors.py:107`) | Separate `Selector` and `EdgeSelector` types | Type error instead of a runtime `TypeError` | Adjustment `where=` must accept both (an enum) | **Adopt** |
| B8 | Two expression languages on `main` (`RateOps` and `OutputExpr`); the unified post-stage design is planned (steps 37–38) | Implement the planned design directly: post nodes `Saved`, `OutputRef`, `PostOp` | One language, matches the summer4 roadmap | Ahead of summer4: if summer4 changes the plan, Rust must follow | **Adopt; confirm (Q1)** |
| B9 | Properties are runtime values identified by **name** | Runtime `Property` in the core; optional `#[derive(Property)] enum State { S, I, R }` sugar for Rust users | Typed trait names (`State::I`) | Two ways to spell it | **Optional sugar later** |
| B10 | Mutable `FlowModel` (`stratify` in place, `copy()`), frozen `CompiledModel` | `&mut self` builder plus `Clone`; `compile(&self) -> Result<CompiledModel>`; `CompiledModel: Send + Sync` | Thread-safe sharing across chains | None material | **Adopt** |
| B11 | Exceptions (`ValueError`, `TypeError`, `KeyError`) with prose messages | `Result<T, Error>` (`thiserror` enums with structured fields); Python maps them to the same exception classes and messages | Explicit failure paths; testable message parity | Message drift needs tests | **Adopt** |
| B12 | jit-cache identity machinery: digests, `_rate_bytes`, `named()`, `id(fn)` keying, `box_float_leaves` | Not needed (no JIT). Keep a structural hash only for caching compiled models and for parity identity | Removes a class of silent miscompiles (`docs/dev/rate-expressions.md` § escape hatches) | `named` becomes a no-op | **Adopt** |
| B13 | Leading batch dimensions on `y` everywhere (`vmap`-friendly kernels) | Single-trajectory kernels; batching by parallel calls (rayon) or lane-generic tapes; the Python wrapper handles `vmap` via `pure_callback` | Simpler kernels | Batched numpyro chains need the wrapper's batching rule | **Adopt; Q10** |
| B14 | Accepts any diffrax solver, controller, adjoint and event object (composability rule, `AGENTS.md`) | A closed set behind a `Solver` trait: Euler, Tsit5 + PID (diffrax parity), later Dopri5, Heun, ROCK4 and implicit solvers; no events in the MVP | Parity and AD control | Loses "bring your own diffrax object" | **Adopt for the MVP; Q7** |
| B15 | float32 is available by turning x64 off | f64 only (lane-generic types are internal) | Simpler; matches summer4's default | No f32 speed mode | **Adopt** |
| B16 | Calendar time (`Epoch`, datetime, pandas resample) on `Output` | Numeric model time only in Rust; calendar in the Python wrapper | Smaller core | Duplicated in Python | **Adopt** |
| B17 | `prepare_fn(params) -> params'`, an arbitrary pytree transform | Run-stage expressions only (`field_refs(defer(f)(Params()))` style through the registry) | One mechanism | Ports that use `prepare_fn` must be rewritten | **Adopt; part of Q3** |
| B18 | Entry-flow weight grouping inferred from the rate expression's structure (`_sum_over_property_name`) | Inferred from the compile-time value kind (`Grouped(p)`), or explicit | Same behaviour, but principled | None | **Adopt** (no user-visible change) |

---

## 5. MVP parity targets

### 5.1 Ladder (simplest first)

| # | Source | Compartments / flows | Features exercised | Notes |
|---|---|---|---|---|
| P1 | `tests/helpers/loss.py:31` `analytic_sir_model` | 3 compartments / 2 transitions (2 edges) | constant rates, Euler (dt 1e-4, 10k steps), dopri5 (rtol 1e-8), y0 gradient | closed form `S = 999·e^{-0.3t}` (`tests/test_solvers.py:64-88`) |
| P2 | `docs/guide/01-basic-model.ipynb` | 3 / 2 | whole-population frequency FOI, `Param`, initial population, `SavePlan(ts=0..100, 101 points)`, default Tsit5/PID, dt 0.1, parameter sweep | first diffrax-parity target |
| P3 | `docs/guide/09-predator-prey.ipynb` | 2 / 5 (2 entry, 3 exit); lumped variant 2 / 4 | `EntryFlow`, `ExitFlow`, `Reduce(where)`, `FlowRef("predation").sum_by()` (topological order), product of two `Reduce`s, `FlowMass` outputs, 401 save points | model equivalence (flow vs lumped) is a test summer4 already makes |
| P4 | `docs/guide/03-rates.ipynb` | 3 / 2 | `maximum(Param − 0.004·Time, 0.1)`, `exp`, `np.sin` seasonal, `defer(lockdown_rate)` with `jnp.where`, `field_refs(defer(season)(Params(), y=StateArray(), t=Time()))` | **needs the B3/B4 decision**; the non-`defer` cells are MVP |
| P5 | `docs/guide/05-stratification.ipynb` | (a) SIR × age(2) = 6 / 2 (4 edges); (b) ragged stage(3) × focus(2 on `active`) = 4 / 2 | `model.stratify`, `Multiply(where=age)`, `Split` initial population; OutputSet `sum_by(age)`, ratios, `FlowMass(...).sum_by(age, side="dest")`, `cumulative_integral`; dynamic `split={focus: {low: 1-p, high: p}}`; `Dest(...)` adjustments | ragged maps and dynamic split |
| P6 | `docs/guide/06-mixing.ipynb` | SIR × age(3) = 9 / 3 | FOI `group_by=age` with a static row-normalised `MixingMatrix` (two matrices), `TraitChain` ageing with rates 1/15 and 1/45, default `EVERYTHING` plan (201 saves), flow outputs `sum_by(age, side="source")` | mixing and pairing |
| P7 | `docs/guide/08-calibration.ipynb` | 3 / 2 (N = 10 000) | `FlowMass` target, `Poisson("sum")`, `Uniform` prior, `BayesianModel.log_likelihood` and its gradient | first log-likelihood and gradient parity; numpyro wrapper smoke test |
| P8 | `benchmarks/tb_scale.py` (Kiribati-shaped) | 160 (10 states × 8 ages × 2 reach) / 35 named flows, about 790 edges (hand count; verify on export) | listed below | the MVP's "TB-like stratified model with mixing" |
| P9 (stretch) | downstream ports: Kiribati (`monash-emu/kiribati-tb-summer4`), tb_macro (ragged clinical × infectious), tb_acf (from the spike) | Kiribati 160 states / 1 494 edges per the spike | real data, stiffness (Kiribati), several settings (tb_acf) | outside this repository; Kiribati tests the stiff-solver path |

Features P8 (tb_scale) exercises:
- FOI: generalised kind with `exponent=Param`, compartment-level infectiousness pairs, a
  time-varying mixing matrix `Lookup(Param("mixing")[186×8×8], floor(Time()-1850))` with
  `normalize="none"`.
- Flows and adjustments: `Multiply(rel_sus)` per infection flow, `TableInterp` death rates
  (`Data.table(...).interp`), `ExitFlow(Everything())`, `EntryFlow` with
  `FlowRef("death").sum_by(age)` (entry grouping), `TraitChain.from_breakpoints` ageing.
- Initial population: `Split` and `REMAINDER`.
- Outputs: about 150 with `midpoint`, `cumsum(start=2020)`, ratios and `Param` scaling; yearly
  saves 1850–2035 (186 points).

Additional unit-level parity corpora worth porting as golden cases:
- `tests/test_epi_foi.py`, `tests/test_epi_generalised.py`, `tests/test_epi_multistrain.py` (FOI kinds,
  `per_trait`);
- `tests/test_table_interp.py`, `tests/test_time_varying.py`;
- `tests/test_initial_population.py`, `tests/test_param_split.py` (dynamic split);
- `tests/test_adjust_precedence.py`, `tests/test_sum_by.py`, `tests/test_cumulative_integral.py`.

### 5.2 How summer4 itself tests numerical equivalence

| Kind of check | Tolerance in summer4 tests | Example |
|---|---|---|
| Refactor that must not change numbers (fused updates) | exact (`rtol=0, atol=0`) or `1e-10` | `tests/test_fuse_compartment_updates.py:49`, `:113` |
| Hoisting on or off | `rtol=1e-5` (trajectories) | `tests/test_hoisting.py:136-150` |
| Fused reductions | "agree to rounding": vector field 3e-16, gradients 1e-14 (CHANGELOG 0.3.0a6) | `tests/test_fuse_reductions.py:184` |
| Against an analytic solution | `rtol=1e-5` with dopri5 rtol 1e-8 | `tests/test_solvers.py:88` |
| Euler against dopri5 | `rtol=1e-4, atol=1e-4` | `tests/test_solvers.py:50` |
| Gradients across backends | `rtol=1e-3` | `tests/test_solvers.py:59` |
| Most value tests | `rtol=1e-5`/`1e-6` (141 uses), `atol=1e-10` (31) | `grep` over `tests/` |

There are no stored goldens from summer4 runs. Port parity (Kiribati, tb_macro) is defined
against golden outputs of the original library (`docs/evaluation/tb-ports.md`).

### 5.3 Proposed parity levels for summer4rust

| Level | Compared | Proposed tolerance |
|---|---|---|
| L0 structure | pmap codes and parent rows, per-flow `src_idx`/`dest_idx`, weights, scales, adjustment masks, pair codes, dynamic-split arrays, topological order | integers exactly equal; floats `rtol 1e-15` (or edges compared as sorted sets if Rust's edge order differs) |
| L1 run stage | hoisted values, y0 | `rtol 1e-14` |
| L2 vector field | dy and per-flow masses at about 10 sampled `(t, y)` points per model | `rtol 1e-12` (summation order only) |
| L3 trajectory | Euler: all saves; Tsit5/PID: saves **and step counts** (accepted, rejected) | Euler `rtol 1e-10`; Tsit5 `rtol 1e-6, atol 1e-9·scale` as the acceptance bar, with ~1e-9 expected when the step sequences coincide (discontinuities from `floor(Time())` or step interpolants can flip one accept/reject decision) |
| L4 outputs | every named `OutputSet` output | same as L3 |
| L5 log-likelihood and gradient | `BayesianModel.log_likelihood` value, and `jax.grad` with respect to prior sites | value `rtol 1e-6`; gradient `rtol 1e-5` (or 1e-3 if the controller-differentiation question Q8 goes the other way) |

### 5.4 What to export from Python

A small exporter (`tools/export_summer4.py`) depends on a pinned summer4 tag. It writes one
directory per case:

- **`model.json`** (serde-readable):
  - the summer4 version and git SHA;
  - properties, and the pmap `history` (stratifications with selectors as JSON trees);
  - flow **declarations** (so Rust re-runs its own compile);
  - expression trees as a node table with ids, which preserves sharing; `Defer` by registry name;
  - adjustments with precedence, pairing, splits, the initial population, the parameter
    layout, the `SavePlan`, the `OutputSet` DAG, targets and likelihoods;
  - the solver configuration: name, rtol, atol, dt, t0, t1, `max_steps`, and the diffrax
    controller's fields read from the object.
- **`arrays.npz`** (read with `ndarray-npy`):
  - the compiled index arrays, weights, scales and masks (L0), and the hoisted values and y0 (L1);
  - the vector-field samples (L2), saves and solver statistics from the JAX run (L3), and the
    evaluated outputs (L4);
  - the log-likelihood and its gradient (L5).

The exporter reads public summer4 objects where possible: `CompiledModel.flows`, `edge_maps`,
`hoist_table`, `init_plan`, `prepare`, `observe`. The spike's exporter broke on private APIs
(`_filtered_plan`, `Prepared`, `group_requests`), so the exporter should stay thin and pinned.

---

## 6. Proposed crate layout

```
summer4rust/
  crates/
    summer4-taxonomy   Property, Trait, Selector/EdgeSelector, Kleene, PropertyMap (stratify, select,
                       partition, group_by), EdgeMap. Deps: none beyond smallvec/indexmap.
    summer4-expr       Node, Expr<S> + Stage/Join markers, op enums, value-kind inference,
                       children walk, param paths, structural hashing, DeferFn/CustomNode traits.
    summer4-model      Flow declarations, joins/actualize, TraitChain/Matrix, splits, adjustments,
                       InitialPopulation, ForceOfInfection/MixingMatrix, FlowModel → CompiledModel;
                       the tape compiler (run/step tapes, workspace plan), interpreter generic over
                       Scalar, per-instruction VJP/JVP. Implements solve::OdeSystem.
    summer4-solve      OdeSystem trait (rhs, rhs_vjp, save, save_vjp — cf. the spike's Model trait),
                       Euler, Tsit5 + PID with diffrax-identical controller and dense output,
                       save groups, max_steps/failure semantics, discrete adjoint; later Dopri5,
                       Heun, ROCK4, implicit (faer). Independent of model so solvers test on toys.
    summer4-outputs    Quantity, SavePlan, Output + post ops (with VJPs), OutputSet (post tape),
                       Target/TargetSet, likelihoods (Normal, Poisson, NB2; mean/sum).
    summer4-derive     #[derive(Params)] (later #[derive(Property)]).
    summer4            Facade: re-exports, prelude, `run`/`log_likelihood_and_grad` conveniences.
    summer4-py         pyo3 + numpy + maturin cdylib: Rust-backed Python API, JSON/npz loader,
                       and a JAX wrapper (jax.pure_callback inside jax.custom_vjp) for numpyro.
    summer4-parity     dev-only: loads exports (serde_json, ndarray-npy), runs L0–L5, criterion benches.
  tools/export_summer4.py   pinned-summer4 exporter (§5.4)
  NOTICE                    summer4 is Apache-2.0 (pyproject.toml:7); keep attribution for ported logic.
```

The dependency order is taxonomy → expr → model → (solve ← model implements it) → outputs →
summer4 → py.

`summer4-calib` (priors, bijectors, a Rust posterior, nuts-rs) is deliberately post-MVP.

---

## 7. Open questions for the user

1. **Target design.** Port summer4's *planned* unified idiom (post-stage nodes, typed stages:
   steps 36–38 and 43), even though `main` still has `OutputExpr` and runtime-only stages? I
   recommend yes.
2. **How Python users author models.** The options:
   - (a) build in summer4 and export to Rust (needs summer4 and JAX installed);
   - (b) a summer4-like Python API backed by Rust classes;
   - (c) both.

   I recommend (b), with (a) only as the parity tool.
3. **Python-callable doors** (`defer`, `Transform`, `prepare_fn`, FOI `kind=callable`, `defer`
   over outputs). The options:
   - a Rust registry only;
   - plus Python callbacks without gradients;
   - drop them.

   Which ones are in the MVP?
4. **Comparison and `Where` nodes in rates** (B4): accept a break with summer4's rule that masks
   belong to `Selector`, so that common `defer` uses become built in?
5. **Parameters:** is a flat `&[f64]` plus a named layout, with optional `#[derive(Params)]`,
   acceptable? Are nested pytree parameters (NamedTuples) needed?
6. **Properties:** runtime-only (recommended), or also derive-able Rust enums?
7. **Solvers in the MVP:** Euler and Tsit5 + PID only, or also the named `heun` and `dopri5`
   (fixed step unless tolerances are given)? When does ROCK4 or an implicit solver come in, for
   Kiribati-like stiffness?
8. **Gradient parity standard:** match diffrax `RecursiveCheckpointAdjoint` exactly, including
   any differentiation through the step-size controller? Or accept the frozen-step discrete
   adjoint (spike), with a looser gradient tolerance?
9. **Tolerances:** are the L0–L5 targets in §5.3 acceptable as the definition of "matches within
   reasonable tolerance"?
10. **Batching for numpyro:** `vmap` over chains through `pure_callback` with
    `vmap_method="sequential"`, or a batched Rust entry point (rayon)? Is multi-chain NUTS
    in-process a requirement?
11. **Priors:** keep them in numpyro for the MVP, with Rust supplying only the log-likelihood and
    its gradient?
12. **Version tracking:** pin to `v0.3.0a6`? summer4 changes weekly; who updates the exporter
    and goldens, and on what cadence?
13. **Fused reductions and summation order:** may Rust use different but equivalent summation
    orders (ulp-level differences, as summer4's own `fuse_reductions` does), or must L2 be bitwise
    for some models?
14. **Scope of outputs:** are calendar/epoch features and pandas conversions needed in the Rust
    Python API, or left to Python?
