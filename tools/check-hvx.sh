#!/bin/bash
# Run production Rust slice bodies with the SDK simulator's CRT and a C reference.
# Requires a release firmware build and the Hexagon tools on PATH.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
deps="${CARGO_TARGET_DIR:-$root/target}/hexagon-unknown-none-elf/release/deps"
work=$(mktemp -d "$deps/hvx-test.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
python3 - "$root" <<'PY'
from pathlib import Path
import sys
src = Path(sys.argv[1]) / 'src'
main = (src / 'main.rs').read_text()
compute = (src / 'compute.rs').read_text()
part = main[main.index('#[inline(always)]\nunsafe fn init_dot_vectors'):main.index('/// Convert IEEE 754 fp16 bits')]
assert part.count('unsafe fn mat') == 3
dq = main[main.index('// VLUT16 bank zero'):main.index('/// Streaming read-only HVX')]
part += dq.replace('unsafe fn dequant_q4_hmx_tiles', '#[unsafe(no_mangle)] pub unsafe extern "C" fn dequant_q4_hmx_tiles')
constants = compute[compute.index('pub(super) const AFFINE'):compute.index('// One synchronous')]
flag = next(line for line in main.splitlines() if line.startswith('const GROUP16:'))
Path('kernels.rs').write_text('''#![no_std]
#![feature(asm_experimental_arch)]
use core::{arch::asm,ptr::write_volatile};
''' + flag + '\n' + constants.replace('pub(super) ', '') +
    part.replace('unsafe fn mat', '#[unsafe(no_mangle)] pub unsafe extern "C" fn mat'))
PY
RUSTC_BOOTSTRAP=1 rustc --edition 2024 --target hexagon-unknown-none-elf \
    -C target-cpu=hexagonv73 -C target-feature=+hvxv73,+hvx-length128b \
    -C opt-level=3 -C panic=abort --crate-type lib --emit=obj -A unused_mut \
    -L "dependency=$deps" --extern "compiler_builtins=$(ls -t "$deps"/libcompiler_builtins*.rlib | head -1)" \
    --extern "core=$(ls -t "$deps"/libcore*.rlib | head -1)" kernels.rs -o kernels.o
hexagon-clang -O2 -mv73 -mhvx "$root/tools/check-hvx.c" kernels.o -o check-hvx
hexagon-sim -mv73 -q -r check-hvx
