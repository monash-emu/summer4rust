#!/usr/bin/env bash
# Sync this working tree to the build laptop and run a pixi task there through devq.
#
#   scripts/laptop.sh test              # devq build -- pixi run test
#   scripts/laptop.sh -e parity pytest  # pixi run -e parity pytest
#   LAPTOP_BENCH=1 scripts/laptop.sh bench   # devq bench --strict instead of devq build
#
# Environment: LAPTOP_HOST (default "laptop"), LAPTOP_DIR (default "dev/EMU/summer4rust",
# relative to the remote home). Build output and the pixi env stay on the laptop.
set -euo pipefail
host="${LAPTOP_HOST:-laptop}"
dir="${LAPTOP_DIR:-dev/EMU/summer4rust}"
root="$(cd "$(dirname "$0")/.." && pwd)"

rsync -az --delete \
  --exclude '/target/' --exclude '/target.noindex/' --exclude '/.pixi/' \
  --exclude '__pycache__/' --exclude '*.so' --exclude '/.git/' \
  "$root/" "$host:$dir/"

if [[ $# -eq 0 ]]; then set -- toolchain; fi
quoted="$(printf '%q ' "$@")"
if [[ -n "${LAPTOP_BENCH:-}" ]]; then
  runner="devq bench --strict --opportunistic --wait ${LAPTOP_BENCH_WAIT:-1800} --"
else
  runner="devq build --"
fi
status=0
ssh "$host" "export PATH=\$HOME/.pixi/bin:\$HOME/.devq/bin:\$PATH; cd $dir && $runner pixi run $quoted" || status=$?

# Lockfiles are resolved on the laptop; bring them back so they get committed.
for f in pixi.lock Cargo.lock; do
  rsync -az "$host:$dir/$f" "$root/$f" 2>/dev/null || true
done
exit "$status"
