# summer4rust

A Rust port of [summer4](https://github.com/monash-emu/summer4), Monash EMU's compartmental
modelling platform.

**Status: research and planning.** Nothing here is usable yet. See [docs/plan.md](docs/plan.md)
for the research and MVP plan, and [docs/research/](docs/research/) for the reports behind it.

## Aims

- Keep summer4's concepts and ethos: properties and traits, selector algebra, property maps and
  stratification, flows, lazy rate expressions with stages, outputs, priors and likelihoods.
- Use what Rust is good at: algebraic data types, compile-time checking of things summer4 checks
  at run time, and fast, allocation-free numerical kernels (SIMD where it pays).
- **MVP:** ODE models whose outputs match their JAX-compiled summer4 counterparts within stated
  tolerances, callable from Python (for example, to calibrate with numpyro).
- JIT compilation is out of scope for now.

## Getting started

```bash
pixi install
pixi run test
```

[pixi](https://pixi.sh) provides the Rust toolchain, so nothing else needs installing. See
[AGENTS.md](AGENTS.md) for how the project is developed, including how builds run and how
development sessions are recorded in [provenance/](provenance/).
