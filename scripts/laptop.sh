#!/usr/bin/env bash
# Sync this working tree to the build laptop and run a pixi task there through devq.
#
#   scripts/laptop.sh test              # devq build -- pixi run test
#   scripts/laptop.sh -e parity pytest  # pixi run -e parity pytest
#   LAPTOP_BENCH=1 scripts/laptop.sh bench   # devq bench --strict instead of devq build
#
# Environment: LAPTOP_HOST (default "laptop"), LAPTOP_DIR (relative to the remote home; default
# "dev/EMU/summer4rust-builds/<name of this checkout's folder>", so every checkout or worktree gets
# its own folder and parallel lanes never overwrite each other). Build output and the pixi env
# stay on the laptop. LAPTOP_ENV: space-separated variable names; each one that is set here is
# exported on the laptop before the command runs (unset names are skipped), e.g.
# LAPTOP_ENV="P9_SEED P9_SMOKE" P9_SEED=1 scripts/laptop.sh ... (the local fallback inherits them).
#
# Fallback (maintainers' decision, 2026-12-03): when the laptop doesn't answer SSH, the same pixi
# task runs here, through this machine's devq queue, in this working tree. LAPTOP_NO_FALLBACK=1
# turns that off (the script then exits 255).
set -euo pipefail
host="${LAPTOP_HOST:-laptop}"
root="$(cd "$(dirname "$0")/.." && pwd)"
dir="${LAPTOP_DIR:-dev/EMU/summer4rust-builds/$(basename "$root")}"
if [[ $# -eq 0 ]]; then set -- toolchain; fi

if ! ssh -o ConnectTimeout=8 -o BatchMode=yes "$host" true 2>/dev/null; then
  if [[ -n "${LAPTOP_NO_FALLBACK:-}" ]]; then
    echo "laptop.sh: $host is unreachable and LAPTOP_NO_FALLBACK is set" >&2
    exit 255
  fi
  echo "laptop.sh: $host is unreachable; running on this machine through devq instead" >&2
  cd "$root"
  if [[ -n "${LAPTOP_BENCH:-}" ]]; then
    exec devq bench --strict --opportunistic --wait "${LAPTOP_BENCH_WAIT:-1800}" -- pixi run "$@"
  fi
  exec devq build -- pixi run "$@"
fi

rsync -az --delete \
  --exclude '/target/' --exclude 'target.noindex/' --exclude '/.pixi/' \
  --exclude '__pycache__/' --exclude '*.so' --exclude '/.git/' --exclude '/.claude/' \
  "$root/" "$host:$dir/"

quoted="$(printf '%q ' "$@")"
if [[ -n "${LAPTOP_BENCH:-}" ]]; then
  runner="devq bench --strict --opportunistic --wait ${LAPTOP_BENCH_WAIT:-1800} --"
else
  runner="devq build --"
fi
exports=""
for name in ${LAPTOP_ENV:-}; do
  if [[ -n "${!name+x}" ]]; then exports+="export $name=$(printf %q "${!name}"); "; fi
done
status=0
ssh "$host" "export PATH=\$HOME/.pixi/bin:\$HOME/.devq/bin:\$PATH; ${exports}cd $dir && $runner pixi run $quoted" || status=$?

# Lockfiles are resolved on the laptop; bring them back so they get committed.
for f in pixi.lock Cargo.lock; do
  rsync -az "$host:$dir/$f" "$root/$f" 2>/dev/null || true
done
exit "$status"
