# 0002. Python users define models through a Rust-backed API

- Status: accepted by the maintainers, 2026-12-03 (was open decision D2).
- Decision: the Python package exposes a summer4-like model-building API whose classes are backed
  by Rust (PyO3). Exporting a model from summer4 itself (`tools/export_summer4.py`) is kept only as
  the parity-testing tool, not as a user workflow.
