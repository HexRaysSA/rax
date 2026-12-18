#!/usr/bin/env bash
# Build the freestanding pre-ARMv6 (ARMv4 / ARMv4T / ARMv5T / ARMv5TE / ARMv5TEJ)
# differential-test oracle as a pure ARMv4 soft-float static ELF with zero libc
# dependency so it runs on `qemu-arm -cpu sa1100`, `ti925t`, `arm946`, and `arm926`.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ARM32_PREV6_CC:-}" ]]; then
    cc="$ARM32_PREV6_CC"
elif command -v arm-linux-gnueabi-gcc >/dev/null 2>&1; then
    cc="arm-linux-gnueabi-gcc"
else
    cc="${ARM32_CC:-arm-linux-gnueabihf-gcc}"
fi
out="${1:-$here/oracle-prev6}"
if ! command -v "$cc" >/dev/null 2>&1; then
    echo "cross compiler '$cc' not found" >&2
    exit 1
fi
"$cc" -ffreestanding -nostdlib -static -O2 -marm -march=armv4 -mfloat-abi=soft \
    -Wl,-Ttext=0x00400000 \
    -fno-builtin -fno-stack-protector -Wall -Wextra \
    -o "$out" "$here/oracle-prev6.c"
echo "$out"
