#!/usr/bin/env bash
# Run a command inside the probe crate with the private toolchain: run.sh cargo run --release ...
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROBE_DIR"
exec "$@"
