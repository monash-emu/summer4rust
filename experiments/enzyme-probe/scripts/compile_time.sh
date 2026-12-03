#!/usr/bin/env bash
# Wall-clock of clean and incremental fat-LTO release builds of the probe crate.
set -euo pipefail
now() { python3 -c "import time;print(time.time())" 2>/dev/null || date +%s; }
for i in 1 2; do
  cargo clean -p enzyme-probe --release 2>/dev/null || true
  s=$(now); cargo build --release --bins 2>&1 | tail -1; e=$(now)
  echo "clean build $i: $(echo "$e - $s" | bc) s"
done
touch src/sir.rs
s=$(now); cargo build --release --bins 2>&1 | tail -1; e=$(now)
echo "rebuild after touching sir.rs: $(echo "$e - $s" | bc) s"
