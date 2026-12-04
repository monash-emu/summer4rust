# P9P: tape profile of the P9 gradient

Card P9P. Feature `tape-profile` (off by default) on `summer4-model` (forwarded by
`summer4-outputs`) counts calls and accumulates nanoseconds per `Instr` kind, forward and reverse
(`summer4_model::tape::profile`). Everything is `cfg`-gated: the default build has no timers,
atomics or thread-locals. `timing_p9` prints the table when the feature is on:

    scripts/laptop.sh test --release -p summer4-outputs --features tape-profile \
        --test p9_likelihood timing_p9 -- --ignored --nocapture

## Status of the timings: indicative only

No strict bench window was available: `devq bench --strict --opportunistic --wait 1500` exited 75
(a 5-hour job from another session held the machine). The profile below came from a normal
`devq build` run on a loaded machine, release build, so absolute values are inflated (the
profiled gradient took 6 to 10 ms against 2.8 ms in the last release measurement). Use the
shares, not the milliseconds. A strict bench for the profile-off gradient time is still to run.

## Profile (per gradient, 64 states, 16x16 mixing; call counts are per gradient)

Each instruction pays about 25 ns of timer cost (measured on the trivial `Zero` kind), so the
many one-element instructions are over-weighted. "Corrected" subtracts 25 ns per call.

P9_linear (P9_smooth is within 1 point on every row; it has `HermiteInterp` 4.2% in place of
`Interp` 2.5%):

| Kind | fwd calls | fwd us | rev calls | rev us | % raw | % corrected (approx.) |
|---|---:|---:|---:|---:|---:|---:|
| Binary (all ops) | 18179 | 836 | 6377 | 728 | 29.7 | 35 |
| &nbsp;&nbsp;Binary.Mul | 15140 | 413 | 5305 | 414 | 23.5 | n/a |
| &nbsp;&nbsp;Binary.Div | 3025 | 133 | 1058 | 52 | 5.2 | n/a |
| ScatterAdd | 24200 | 891 | 8464 | 303 | 22.6 | 14 |
| FlowMass | 12100 | 565 | 4232 | 310 | 16.6 | 17 |
| MatVec | 3025 | 350 | 1058 | 149 | 9.4 | 15 |
| SegmentSum | 6050 | 344 | 2116 | 100 | 8.4 | 9 |
| MaskSelect | 6050 | 172 | 2116 | 62 | 4.4 | 4 |
| Interp | 3025 | 104 | 1058 | 30 | 2.5 | |
| Gather, Unary, Zero | | | | | 2.0 each | |

(The per-op split of Binary came from a later run of the same build; its percentages are of the
same total.)

Reading: the gradient is about 50 000 instruction executions, almost all one-element scalar ops
(an ODE step is roughly 17 instructions, run about 3000 times). No single kind clearly exceeds
25% once Binary is split by op (`Mul` 23.5% raw). Binary as a whole is above 25% only after
counting all its ops together, and its cost is per-instruction overhead (slot lookup, match,
bounds checks), not arithmetic. A per-op specialisation would save little and the card limits
fixes to kinds above 25% that fit, so no interpreter change was made.

## Before / after

No interpreter code changed in the default build, so the gradient time and results are the same
by construction: last release measurement about 0.7 ms per value and 2.8 ms per gradient
(strict bench not re-run, see above). The feature-on timings (6.1 to 9.6 ms per gradient) include
timer cost and are not comparable.

## Numerics

Unchanged (no numeric code touched). Passing: `parity_l1l2 p9` (2), `p9_likelihood` (6, plus 1
ignored), `gradients` (16), `summer4-model --lib tape` (30), the profile unit test (feature on),
and `quick`.

## Left for later

* A strict bench of `timing_p9` (profile off) once the machine is quiet.
* The real lever is fewer, larger instructions: fusing the per-step scalar `Binary`, `FlowMass`
  and `ScatterAdd` chains in the lowering, not speeding up each instruction.
