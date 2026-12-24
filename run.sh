#!/usr/bin/env bash
# Build rax and boot a local x86-64 Linux kernel (RAX_KERNEL or linux/vmlinux) on
# the software emulator with the included initrd. The repository includes no
# vmlinux: run `make linux` on an x86-64 host first, or set RAX_KERNEL to another
# x86-64 kernel.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

if [[ -n ${RAX_KERNEL:-} ]]; then
    KERNEL=$RAX_KERNEL
elif [[ -f "$SCRIPT_DIR/linux/vmlinux" ]]; then
    KERNEL="$SCRIPT_DIR/linux/vmlinux"
elif [[ -f "$SCRIPT_DIR/linux/vmlinux-6.17.0-8-generic" ]]; then
    KERNEL="$SCRIPT_DIR/linux/vmlinux-6.17.0-8-generic"
else
    KERNEL="$SCRIPT_DIR/linux/vmlinux"
fi
INITRD=${RAX_INITRD:-"$SCRIPT_DIR/guests/initrd/initrd.cpio.gz"}
ARCH=${RAX_ARCH:-x86-64}
BACKEND=${RAX_BACKEND:-emulator}
MEMORY=${RAX_MEMORY:-512M}
CMDLINE=${RAX_CMDLINE:-"console=ttyS0 earlycon=uart,io,0x3f8 earlyprintk=serial,ttyS0,115200 rdinit=/init root=/dev/ram0 nokaslr noapic nolapic nosmp mitigations=off tsc=reliable nohz=off clocksource=tsc"}

if [[ ! -f "$KERNEL" ]]; then
    echo "kernel not found: $KERNEL" >&2
    echo "Set RAX_KERNEL=/path/to/vmlinux or build/provide linux/vmlinux." >&2
    exit 1
fi

if [[ ! -f "$INITRD" ]]; then
    echo "initrd not found: $INITRD" >&2
    echo "Set RAX_INITRD=/path/to/initrd.cpio.gz or provide guests/initrd/initrd.cpio.gz." >&2
    exit 1
fi

cargo build --release --bin rax

if [[ -t 0 && -t 1 ]]; then
    SAVED_STTY=$(stty -g)
    cleanup() {
        stty "$SAVED_STTY"
        echo
        echo "VM exited."
    }
    trap cleanup EXIT
    stty raw -echo
fi

"$SCRIPT_DIR/target/release/rax" \
    --arch "$ARCH" \
    --backend "$BACKEND" \
    --memory "$MEMORY" \
    --kernel "$KERNEL" \
    --initrd "$INITRD" \
    --cmdline "$CMDLINE"
