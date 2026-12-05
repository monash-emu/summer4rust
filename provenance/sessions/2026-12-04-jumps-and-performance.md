---
node: S-838f5492
date: 2026-12-04
title: "Jump times (D14) and the performance track (Phases A–C)"
model: claude-opus-5-5
branch: phase3/jump-times, phase4/perf
---

# Jump times and the performance track

This continues the P9 session (`2026-12-03-p9-age16.md`), after PR #2 opened.

## Goal

The maintainers asked for three things:
- open the P9 pull request;
- pass interpolation knots to the solver as jump times;
- start a performance track: SIMD and vectorisation first, then hoisting, then ideas borrowed from XLA.

Partway through, they moved the remaining implementation from Claude subagents to Cursor (Auto model).

## What happened

1. **P9 pull request.** PR #2 opened, stacked on #1.
2. **Two Opus specs, written in parallel:** jump times (`docs/specs/jump-times.md`) and the performance plan with Phase A (`perf-track.md`, `perf-phase-a.md`). The build machine's disk filled while they were writing. The specs survived; the agents' last fixes were reapplied once the maintainers freed space.
3. **Jump times, cards SJ1–SJ6** (Sonnet subagents in worktrees, at most two at once). The work covered:
   - solver clipping that mirrors diffrax;
   - toy and P9 references with jump times;
   - breakpoint collection from the model;
   - the `jumps=` keyword in Rust and Python;
   - P9 equivalence tests;
   - a NUTS rerun.

   On the toy linear case with jumps off, Rust and diffrax part ways at the first kink through float-level amplification. By decision 0005 that case's agreement is reported, not asserted.
4. **Performance Phase A, cards A0–A4** (Sonnet). These added:
   - a baseline harness;
   - a reference interpreter, kept for comparison;
   - an equivalence harness that compares bitwise;
   - fast forward and reverse slice kernels;
   - fused lowering (`FlowAccum`, `MatVecT`).
5. **Handover to Cursor.** The maintainers moved the remaining work to Cursor. Each Cursor run got a written brief and its own git worktree. The orchestrator re-ran its tests through devq, then committed and merged.
   - **A4 follow-up:** Cursor fixed a gradient test whose assumption no longer held.
   - **A5:** Cursor measured Phase A.
   - **A6:** Cursor fixed the P7 regression.
6. **Merge.** The jump-times track was merged into the performance track, and a test that failed to compile after the merge was fixed.
7. **Phase B** (Opus spec, Cursor cards B1a, B1b, B2, B4, B5):
   - stage reuse in the adjoint;
   - exact constant folds;
   - vectorised solver loops.

   The orchestrator fixed a panicking source lookup in B1b before merging.
8. **Phase C** (Opus spec, Cursor cards C0–C4):
   - an O(1) activity index;
   - `MulChain`, the exact fusion of parameter-adjustment chains;
   - register-blocked `MatVecT`.

## Results

**Jump times.** On P9-linear:
- the L3 error against the truth falls from 60.5 envelopes (summer4, no jumps) to 1.65;
- the L5 gradient error falls from about 2e-3 to between 1.4e-6 and 3.1e-5;
- steps (124/17) match summer4 run with the same jump times.

NUTS divergences didn't fall: 48 and 27 of 3200 with jumps (two seeds), 39 without, and 17 for summer4. The excess over summer4 is open, and the step-controller hypothesis is withdrawn.

**Performance.** Strict devq bench timings for the 64-state P9-linear gradient, and its step-tape length:

| Stage | Gradient | Step tape (instructions per RHS) |
|---|---|---|
| Reference interpreter | 2.72 ms | 27 |
| After Phase A | 1.50 ms | 18 |
| After Phase B | 1.17 ms | 16 |
| After Phase C | 1.04 ms | 13 |

- **Against JAX:** 1.95× faster than JAX's committed timing for the same gradient.
- **P7:** back to 1.0× the reference after card A6.
- **Results:** every default result is bitwise equal to the reference interpreter.

## Decisions

- **Maintainers:**
  - D-sj-1: jump times on by default, a `jumps=` keyword, and the decision 0005 item 3 exemption;
  - D-perf-1 to D-perf-9: the API additions and the numerics policy;
  - moving the implementation to Cursor.
- **Orchestrator:**
  - the pow derivative at 0⁰ stays 0, as an intended deviation from JAX;
  - for kinked jumps-off toy cases, agreement is reported, not asserted;
  - the tied-tangent fix to the gradient test, rather than narrowing the lowering;
  - the default-kernel fallback for models compiled without a source.

## Open items

- The excess of P9-linear NUTS divergences over summer4 needs a study across several seeds.
- Pull requests for `phase3/jump-times` and `phase4/perf`, if the maintainers want them.
- Card SJ-G: gradients with respect to jump times that are parameters (deferred).
- The order-changing rewrites stay deferred (D-perf-9), with their decision-0005 acceptance protocol.
- The laptop's sccache can't open files in the `py` environment; that environment builds without it for now.
