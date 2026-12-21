# Linux and BusyBox on RAX Comet

Build a Linux 6.12 kernel with a built-in BusyBox 1.37.0 initramfs, then
boot it on the [Hexagon Comet board](../../../../docs/architecture/hexagon/README.md#booting-comet-linux).
Run these commands at the repository root. The default guest is V68.

```sh
cargo build --locked --release --no-default-features --features all-guests,all-personalities --bin rax
python3 tools/generators/hexagon/comet/build.py
target/release/rax --hexagon-board comet --hexagon-isa v68 \
    --kernel target/hexagon-comet/v68/boot.bin
```

Wait for the BusyBox banner and a `#` prompt. Run `uname -a` or
`cat /proc/cmdline`. Press Ctrl-A then `x` to exit. The root filesystem
is in RAM. To save the running shell, supply `--snapshot-out shell.rxc`
at launch, then press Ctrl-A followed by `s`. Restore it with
`target/release/rax --checkpoint shell.rxc`.

## Build host and inputs

Use a Linux host with Python 3.11 or newer, GNU Make, a host C toolchain,
Perl, bc, flex, bison, rsync, tar, xz, gzip, bzip2, curl and the usual kernel
build dependencies. Put Clang, LLD and the LLVM tools with Hexagon support
on `PATH` under their unversioned names. The tested toolchain is LLVM
22.1.8. For example, on a host with versioned LLVM installation directories,
use `export PATH=/usr/lib/llvm-22/bin:$PATH`. Use paths without whitespace.

V4 additionally needs x86-64 Linux and `dpkg-deb`. The builder unpacks a
private Clang 7.1.0, compiler-rt and libtinfo5 under the temporary build
directory. It does not install system packages. No target SDK, prebuilt
root filesystem or root access is required.

[build.py](build.py) lists the download URLs for Linux, BusyBox,
[Qualcomm musl](https://github.com/qualcomm/musl/tree/6d7621470acf277cbb00550655ed7140d3e4cff9),
LLVM compiler-rt and the V4 tools. Every download and cache hit is checked
against [sources.sha256](sources.sha256) before use. To use a prepared
cache, pass `--offline --cache /path/to/cache`. The default cache is
`target/hexagon-comet/cache`. Set `--out` to relocate the output tree and
`-j` to change the number of build jobs.

The builder creates one directory per revision with `boot.bin`, `vmlinux`,
`busybox`, both resolved configurations and `manifest.json`. The manifest
records the compiler version and SHA-256 digests of the source inputs, local
build files and outputs. The initramfs manifest uses a build-relative path
so the embedded kernel configuration stays independent of the output tree.
LLVM 22.1.8 assigned different register pairs to the same Linux
`do_pagemap_cmd` build across repeated compiles. The builder selects the
basic register allocator for `fs/proc/task_mmu.o` to stabilize that output.

## Automated console and checkpoint test

```sh
python3 tools/generators/hexagon/comet/test_comet.py
python3 tools/generators/hexagon/comet/build.py --all
python3 tools/generators/hexagon/comet/smoke.py --all
```

Both build and smoke accept `--isa v4 v5 v55 v60 v62 v65 v66 v67 v68 v69`
or any subset. Use matching `--out` paths and pass `--rax /path/to/rax`
when using a different release binary. The smoke test checks the image
hashes and the kernel and userspace ELF machine flags. It opens a terminal,
boots the actual CLI and verifies PID 1, an attached TTY, the guest machine,
Linux release, command line, arithmetic and a file write. It saves the
running guest, changes the file, exits and restores from the checkpoint
alone. The restored shell must return the original file and execute fresh
commands. Echoing a command cannot satisfy an output check.

Each run leaves `boot.uart`, `resume.uart`, `boot.log` and `resume.log` next
to the image. A missing prompt, unexpected warning, oops, panic or disabled
job control fails the test. The test reports the
[Linux 6.12 clockevent warning](../../../../docs/architecture/hexagon/README.md#booting-comet-linux)
and requires the corresponding mask recovery message. The default timeout
is 300 seconds per response. Override it with `--timeout`.

## Guest configuration

The kernel starts from `comet_defconfig` with one processor, 4 KiB pages,
128 MiB of RAM and no block device. [rax_comet.c](rax_comet.c) is the
only added Linux translation unit. Its Makefile entry registers the board
glue. It publishes the contiguous FLATMEM page count from the low PFN range
when the count is zero, excluding the DMA pool. A zero count would make
`pfn_valid()` reject the vDSO pages. The board also registers a polling
16550A on the standard 8250 driver. [init](init) mounts procfs and sysfs
and gives BusyBox ash a controlling terminal on `ttyS0`.

V4 uses Clang 7.1.0 for userspace and software floating-point routines.
Linux 6.12 needs a newer C compiler. Its integer code is generated with
Clang 22's V5 frontend and [assembled for V4](assemble_v4.py) with Clang 7.
The assembler drops the frontend's V5 ELF attribute directives and emits
V4 object flags. The build checks the final ELF flags of both programs.

For V4, V5 and V55, Linux's `memcpy_likely_aligned.S` includes the old
predicate spelling `if (!p2) jumpr:t r31`. The assembler needs the V60
feature for that spelling in this file. The builder separately assembles
the same function for the requested revision with the hint omitted and
compares the entire text section. Only bit 12 of that jump may differ.
The [V5x instruction encoding](https://docs.qualcomm.com/doc/80-N2040-8/80-N2040-8_REV_H_Hexagon_V5X_Programmers_Reference_Manual.pdf#page=239)
leaves this bit unspecified for an old predicate. The reference object
is never linked.
