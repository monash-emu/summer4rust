#!/usr/bin/env bash
# Idempotent: install a private rustup + the pinned nightly + the Enzyme component.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$RUSTUP_HOME" "$CARGO_HOME"
if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)  triple=aarch64-apple-darwin ;;
    Linux-x86_64)  triple=x86_64-unknown-linux-gnu ;;
    *) echo "unsupported platform" >&2; exit 1 ;;
  esac
  tmp="$(mktemp -d)"
  curl -fsSL "https://static.rust-lang.org/rustup/dist/$triple/rustup-init" -o "$tmp/rustup-init"
  chmod +x "$tmp/rustup-init"
  "$tmp/rustup-init" -y --no-modify-path --profile minimal --default-toolchain none
  rm -rf "$tmp"
fi
rustup toolchain install "$ENZYME_NIGHTLY" --profile minimal --no-self-update
if ! rustup component list --toolchain "$ENZYME_NIGHTLY" --installed | grep -q '^enzyme'; then
  rustup component add enzyme --toolchain "$ENZYME_NIGHTLY" || \
    rustup component add enzyme-preview --toolchain "$ENZYME_NIGHTLY"
fi
rustc --version --verbose
rustup component list --toolchain "$ENZYME_NIGHTLY" --installed
