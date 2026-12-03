# 0003. Models are pure Rust: no Python inside a model

- Status: accepted by the maintainers, 2026-12-03 (settles part of open decision D3).
- Decision: nothing in a model's evaluation (run, step, save or post stage, or their gradients)
  calls back into Python. Python may build models, set parameters, run them and read results.
- Consequence: summer4 features that run Python callables inside the model (`defer`, `Transform`,
  `prepare_fn`, a callable force-of-infection `kind`, `defer` over outputs) are replaced by
  Rust-native equivalents: a wider set of built-in expression nodes, and a registry of named Rust
  functions, generic over the scalar type so gradients come for free. Where a summer4 model needs
  something neither covers, summer4rust is extended rather than calling Python. A user who needs a
  new custom function writes it in Rust.
- Still open: whether the built-in set includes a value-level `Where` and comparisons (D3 in
  `open.md`).
