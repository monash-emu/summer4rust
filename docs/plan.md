# summer4rust: research and MVP plan

Status: draft, 2026-12-03. The research behind it is in [research/](research/). Decisions waiting on
the maintainers are in [decisions/open.md](decisions/open.md).

## 1. What the research settled

The four research tracks were written in parallel and reached the same core design independently.

| Question | Answer | Source |
|---|---|---|
| How does a summer4 model run? | A host-side NumPy **compiler** (taxonomy, joins, index arrays) feeds a JAX vector field: per flow, gathers, elementwise maths and one fused scatter-add. Nothing structural changes at step time. | [A](research/A-summer4-architecture.md) §2 |
| How should Rust evaluate a model? | Compile the expression trees once into three flat, vector-granular **tapes** (run: params → hoisted values and y0; step: the RHS; post: outputs) over a pre-planned f64 workspace, and interpret them. No rustc per model, so models can be defined at run time (from Python too), and none of the spike's giant-function compile times. Per-model code generation stays an optional later backend. | A §3.10 |
| How do we get gradients? | **Our own rules:** a hand-written VJP (and JVP) per tape instruction, plus a **discrete adjoint** over the accepted solver steps (store step-start states, recompute stages). The interpreter is generic over a `Scalar` trait, so `num-dual` gives forward mode and a test oracle. **Enzyme** (`std::autodiff`, nightly only, now a rustup component on aarch64-apple-darwin and x86_64 Linux) is a feature-gated comparison and a second oracle, not the main path. | [B](research/B-autodiff.md), A §3.11 |
| Which ODE solver? | **Our own small solver crate.** No Rust crate reproduces diffrax's controller. summer4's default is Tsit5 with `PIDController(rtol=1e-6, atol=1e-9)` (an I-controller with the default coefficients), `dt0 = dt`, `max_steps = max(4096, ceil(span/dt)·64)`, dense Tsit5 interpolation at save times. diffrax stops gradients through the step-size choice, so a frozen-step discrete adjoint reproduces `jax.grad` exactly. diffsol stays a candidate for implicit methods later. | [C](research/C-solvers-numerics.md) §1–2 |
| SIMD and parallelism? | A single state vector (40–1,500 states) is gather/scatter-bound, so SIMD within one RHS is marginal. SIMD pays **across ensembles** (several parameter sets in structure-of-arrays lanes, like a vmapped solve). Use stable `wide`/`fearless_simd`; `std::simd` is still nightly. Callers own parallelism; release the GIL. `f64::algebraic_*` is stable since 1.98. | C §4–6 |
| Python and numpyro? | PyO3 0.29 + maturin + `numpy`, abi3 wheels. MVP: a JAX `custom_vjp` whose forward pass and VJP are `pure_callback`s into Rust, batch-aware. Later fast path: XLA FFI through a thin shim (no Rust crate implements XLA FFI handlers). Native NUTS (nuts-rs/nutpie) is a later option. | [D](research/D-python-interop-pixi.md) |
| pixi? | Stable Rust 1.100.1 from conda-forge, with clippy, rustfmt and sccache (verified on the build laptop). No Enzyme on conda-forge: an `enzyme` pixi environment bootstraps a pinned nightly with rustup. A `parity` environment holds a pinned summer4 and the JAX stack. | D §3 |
| What does "same output" mean? | Not exact parity ([0005](decisions/0005-equivalence-not-exact-parity.md)). Structure is exact. Numerics are judged by accuracy against a high-accuracy reference (no worse than summer4), agreement within the solver's tolerance envelope, correct gradients, and unchanged inference. | A §5.3, C §6, maintainers |

One finding changes the scope: summer4 `main` (v0.3.0a6) has only partly landed the unified lazy
idiom. The stage is still `Literal["run", "step"]` and `OutputExpr` is still a second expression
language. We propose to port the **planned** design (decision D1).

## 2. Architecture

```
summer4-taxonomy  Property, Trait, Kleene selectors (Selector / EdgeSelector), PropertyMap, EdgeMap
summer4-expr      Expr<S> with sealed stage markers Run <: Step <: Post, op enums, value kinds
summer4-model     flows, adjustments, FOI and mixing, initial population, FlowModel -> CompiledModel,
                  tape compiler and Scalar-generic interpreter with per-instruction VJP/JVP
summer4-solve     OdeSystem trait; Euler, Tsit5 + diffrax-identical PID, dense output, saves,
                  discrete adjoint; later Heun, Dopri5, ROCK4, implicit (faer or diffsol)
summer4-outputs   SavePlan, Output/OutputSet (post tape), targets and likelihoods
summer4           facade and prelude
summer4-py        PyO3 module: summer4-like Python API, JAX custom_vjp wrapper for numpyro
summer4-parity    dev only: loads summer4 exports and checks parity levels L0-L5
tools/export_summer4.py   exporter run against a pinned summer4 (parity environment)
```

`summer4-solve` knows nothing about models, so solvers are tested on toy systems.
`summer4-model` implements `OdeSystem`.

## 3. Phases

Work runs in parallel lanes. Each lane is a subagent in its own git worktree. At most two lanes
build at once, because the build laptop's devq has two slots, shared with other work. The
orchestrating session plans, writes specs for unsettled designs, merges lanes, runs the wide
checks, commits and records provenance.

### Phase 1: foundations (not blocked on any open decision)

| Lane | Work | Done when |
|---|---|---|
| 1a solve | `summer4-solve`: `OdeSystem` trait, Euler, Tsit5 with a diffrax-identical PID controller (t0/t1 tracking, RMS error norm with `atol + rtol·max(|y0|,|y1|)`, factor rules, clip-to-t1), Tsit5 dense output, save rule `(tprev, tnext]`, `max_steps` failure, step tape, discrete adjoint | analytic tests pass; adjoint matches finite differences; zero allocation per step after setup |
| 1b parity | `parity` pixi env with summer4 pinned at v0.3.0a6; `tools/export_summer4.py` writing `model.json` + `arrays.npz` per case; references for ladder cases P1, P2, P3, P5, P6, P7, including diffrax step sequences and gradients | references regenerate reproducibly on the laptop |
| 1c taxonomy | `summer4-taxonomy`: properties, traits, Kleene selector algebra, ragged `PropertyMap` with summer4's row order, `select`/`partition`/`group_by` | unit tests port summer4's taxonomy tests; L0 pmap parity against 1b's exports |
| 1d enzyme | `enzyme` pixi env (pinned nightly via rustup); Enzyme reverse mode on a toy SIR RHS and on the spike's failure patterns (static tables, branches on t) | a short report: works or not, cost, what broke |

Order: 1a and 1b first (they unblock everything else), then 1c and 1d.

**Status (2026-12-03): phase 1 done.**
- 1a: step counts match diffrax exactly on all six solver references; saves and adjoint gradients
  agree to about 1e-14.
- 1b: references for P1, P2, P3, P5 (three variants), P6 (two) and P7.
- 1c: 67 tests, with L0 property-map parity on every exported case.
- 1d: Enzyme correct in every probe, about 1.12x the hand-written VJP's cost (indicative).

Resolved: the solver references' accepted step *times* differ from ours by up to 2.5e-9
relative, while states agree to 1e-14. The cause is not our solver. Two runs of the same JAX
reference code in separate processes disagree by up to 5.6e-10 relative: XLA:CPU reductions are not
bitwise reproducible, and the PID controller amplifies the rounding noise into step times. Step
times are compared at rtol 1e-7 and step counts exactly.

Note for card O2: JAX's `betaln` (the b ≥ 8 branch, `algdiv`) differs from the exact value by up to
6.9e-5 relative. Under decision 0005 summer4rust uses the accurate value (from lgamma) and is scored
against mpmath, not against JAX.

### Phase 2: expressions and models (D1–D3 decided)

Cards and their order are in `docs/specs/expr-model-tape.md` §10 and
`docs/specs/conditions-and-hermite.md` §6. Change from the spec: there is no export loader (card
L1). summer4 can export expression trees only as text, so the parity tests rebuild each ladder
model with the Rust builder API. This also exercises the builder.

An Opus spec first (types, tape instruction set with VJP rules, workspace plan, value-kind
inference, test assertions), then implementation:

- `summer4-expr`: typed stages, op enums, value kinds (B5), the Where/comparison nodes if D3 adopts them.
- `summer4-model`: flows, adjustments, splits, `compile()`, the tape compiler and interpreter.
- Parity P1, P2, P3 at levels L0–L4 against the 1b references, using the 1a solver.

### Phase 3: outputs, likelihood and Python (MVP)

- `summer4-outputs`: post tape, OutputSet, likelihoods (Normal, Poisson, NB2; mean/sum aggregation).
- `summer4-py`: PyO3 module mirroring summer4's model-building API, plus the JAX `custom_vjp`
  wrapper (batched via `vmap_method`); numpyro calibrates P7 end to end.
- Parity P5, P6, P7 at levels L0–L5.

**MVP accepted when** P1–P3 and P5–P7 are equivalent under decision 0005 (exact structure; accuracy, envelope, gradient and inference checks) and P7 calibrates with
numpyro through the Rust model, with a measured speed-up over JAX reported.

### Phase 4: scale and performance

- P8 (`benchmarks/tb_scale.py`, 160 compartments, about 790 edges, time-varying mixing).
- **P9, done (branch `phase2/p9-age16`).** SEIR x age(16), 16x16 mixing, a random walk on beta (linear
  and smooth Hermite). It is equivalent under 0005 and calibrates with numpyro through summer4rust, 2.1x
  to 2.7x faster than summer4's NUTS. Results are in `docs/results/p9-age16.md`; the spec is
  `docs/specs/p9-age16-random-walk.md`.
- AD comparison on the same model: per-instruction VJP vs `num-dual` vs Enzyme (ns per VJP,
  ms per gradient, compile time, correctness over 10^5 calls).
- Ensemble lanes (SIMD across parameter sets), allocation and profiling passes.

### Phase 6: native NUTS

Sample `BayesianModel` posteriors in Rust with nuts-rs (`BayesianModel.sample`), no JAX in the loop. Spec:
`docs/specs/native-nuts.md` (cards N0-N5).

### Later

ROCK4 and implicit solvers for stiff models (Kiribati), XLA FFI fast path, prebuilt wheels, a per-model codegen backend if the interpreter's
overhead ever matters.

**Revisit step-grid reuse once the native Rust NUTS exists** (maintainers, 2026-12-05). Phase D's
frozen grid (one grid per sampling run, recorded after warmup) is shaped by numpyro: it runs whole
trajectories inside a jitted loop, so Rust sees only parameter rows and cannot tell where a trajectory
starts. With our own sampler those limits go, and the variants Phase D had to drop come back into scope:
- re-adapting the grid at each trajectory boundary, or every few trajectories, keeping the target fixed
  within a trajectory;
- a grid per chain, rather than one shared by all chains;
- reusing the current trajectory's forward solve and step record across its leapfrog steps;
- checking local error estimates and re-adapting between trajectories when they exceed the tolerance;
- sharing one grid across lockstep chains, the precondition for SIMD across chains (Phase D's D3).

Phase D's divergence verdict and roughness scan (`docs/results/perf-phase-d.md`, when written) are the
evidence for which of these is worth building. See `docs/specs/perf-phase-d.md` section 1.2.
Exact cumulative observation outputs (Phase 5) are measured in `docs/results/cumulative-outputs.md`;
the spec is `docs/specs/cumulative-outputs.md`.

## 4. Provenance

Each session writes a summarised transcript to `provenance/sessions/`, the agent and session
hierarchy goes into `provenance/graph.jsonl`, and every commit names its nodes in a `Provenance:`
trailer. See [../provenance/README.md](../provenance/README.md).

## Follow-ups found during implementation

- `CompiledModel::allow_hard_conditions(self)` consumes the model and `CompiledModel` isn't
  `Clone`. The Python wrapper therefore recompiles. Add a `&self` form, or make `CompiledModel`
  cheaply cloneable (an `Arc` inside).
- There's no unchecked way to build `Expr<Run>` from a node, so the Python binding, not
  `host_plan`, rejects an initial-population base value that isn't run-stage.
- `initial_state` flattens parameters before checking for an initial population, so a missing
  parameter raises `KeyError` before the "no initial population" `ValueError`.
- `DynFn::out_kind` has no `KindCtx`, so registry elementwise functions can't check array lengths
  against the compartment count.
- `PropertyMap` keeps its query cache in a `Mutex` inside itself. Using it as a hash key trips
  clippy's `mutable_key_type`.
- Dopri5 for P1's second exported run (D20).
- An `Informational` diagnostic for calibrated time switches once jump times (card S-J) land.
- ~~Grouped captures lacked trait labels in `to_frame()`~~ — fixed (`SaveAxis::Prop` saves now carry the property's map); the live D18 check passes.
- `build_problem` (Python) leaks each native `Problem` (`Box::leak`) so cached tapes can borrow it.
  That's fine for one calibration but leaks memory if many problems are built. Hold it in an `Arc` instead.
- Run the strict P7 bench when the laptop is awake: `LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p7`.
- **Jump times (card S-J) for kinked inputs, found on P9-linear.** *Landed (D14, `docs/specs/jump-times.md`): the gradient error fell from about 3e-3 to about 3e-5. NUTS through summer4rust with jumps still diverged on 1.17% of draws in Phase D's control (75 of 6400) against summer4's 0.53%, so the divergence gap is open; the native sampler (Phase 6) reports it again.* Original note: At the run tolerance both
  libraries' gradients are about 1e-3 off the exact gradient there, and NUTS through summer4rust
  diverged on 1.22% of draws against summer4's 0.53% at the same settings. The likely cause is that
  summer4rust's discrete adjoint holds the accepted step times fixed while JAX also differentiates
  through the step-size controller, so at a kink summer4rust's gradient is slightly inconsistent with
  its own log-density. This is a hypothesis. Passing the knots as jump times (D14) should remove both
  effects; re-run P9-linear's gradient and NUTS checks when it lands.
- **diffrax's default adjoint is inexact at tight tolerances.** `jax.grad` through
  `RecursiveCheckpointAdjoint` on a PID Dopri8 solve at rtol 1e-12 was up to 1% wrong on P9-smooth
  (card X3c); `DirectAdjoint` matches finite differences to about 1e-9. The exporter's truth
  gradients now use `DirectAdjoint`. Worth reporting upstream (diffrax or summer4) once there is a
  minimal reproducer.
- **Fewer, longer tape instructions (P9P, B9).** A P9 gradient executes about 50 000 mostly
  one-element instructions. Native cost grows near-linearly with states (slope 0.96 against summer4's
  0.64), so for one gradient call summer4 is about 1.5x faster at 64 states. Vectorise the per-state
  scalar chains in the lowering and fuse the per-stage sequences, then re-run `bench-p9`.
- A clean strict rerun of `bench-p9`: the B9 numbers are indicative (exit 76, then no quiet window).
