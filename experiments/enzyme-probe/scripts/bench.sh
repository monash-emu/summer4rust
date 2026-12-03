#!/usr/bin/env bash
# Runs the prebuilt bench binary (build it first: pixi run -e enzyme enzyme-bench-build).
set -euo pipefail
bin="$CARGO_TARGET_DIR/release/bench"
[[ -x "$bin" ]] || { echo "bench binary missing; run enzyme-bench-build first" >&2; exit 2; }
exec "$bin"
