# Sourced by setup.sh and run.sh. Points rustup/cargo at a private copy inside the project's
# .pixi/ folder, so a user's own rustup is never read or modified.
PROBE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$PROBE_DIR/../.." && pwd)"
# Pinned nightly: rustc 1.102.0-nightly (739adecd4 2026-11-24); has the `enzyme` component for
# aarch64-apple-darwin and x86_64-unknown-linux-gnu.
export ENZYME_NIGHTLY="nightly-2026-11-25"
export RUSTUP_HOME="$PROJECT_ROOT/.pixi/enzyme-rust/rustup"
export CARGO_HOME="$PROJECT_ROOT/.pixi/enzyme-rust/cargo"
export RUSTUP_TOOLCHAIN="$ENZYME_NIGHTLY"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PROJECT_ROOT/target.noindex/enzyme-probe}"
# a machine-wide sccache wrapper would break fat LTO + Enzyme caching assumptions
export RUSTC_WRAPPER=""
export CARGO_BUILD_RUSTC_WRAPPER=""
export PATH="$CARGO_HOME/bin:$PATH"
