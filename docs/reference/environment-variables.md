[← Documentation home](../../README.md)

# Environment variables

`rax` does not use one centralized environment-variable schema. Variables are read by the runtime, helper and build scripts, some tests, or the independent microkernel build. Their scope and stability therefore differ. Prefer CLI or TOML for persistent VM configuration; use environment variables for host tooling, diagnostics, or script overrides.

This page lists the variables for common tasks. Other pages describe these special-purpose variables:

| Variable | Page |
|---|---|
| `RAX_MEMTRACE_PROGRESS` | [Memory trace map](../architecture/user-mode/memory-trace-map.md) |
| `RAX_DARWIN_WARN`, `RAX_DARWIN_NO_HOST_SERVICES` | [Darwin programs](../architecture/user-mode/darwin.md) |
| `RAX_S5L_NAND` and other S5L8900 controls | [iPod touch QEMU handoff](../development/debugging/ipod-touch-qemu-handoff.md) |
| `RAX_GSC_AP_FLASH` and other GSC controls | [GSC handover](../hardware/google-gsc/HANDOVER.md) |

## Runtime logging

### `RUST_LOG`

Controls the `tracing_subscriber` filter used by the command-line binary.

```sh
RUST_LOG=debug ./target/release/rax ...
RUST_LOG=rax_vm=trace ./target/release/rax ...
RUST_LOG=rax_vm::debug::gdb=trace ./target/release/rax ... --gdb 1234
```

Without a valid environment filter, the CLI uses an `info` default. `--gdb-trace` adds the debugger module’s trace directive to the effective filter.

Operational caution: trace-level logs can contain addresses, register values, protocol traffic, paths, and guest-derived data.

## SMIR/JIT runtime controls

These variables are developer controls rather than stable public configuration fields. Keep source and tests authoritative.

`RAX_NO_JIT`, `RAX_JIT_VERIFY`, `RAX_JIT_NO_CALL`, `RAX_JIT_NO_MEM`, `RAX_JIT_STATS` and `RAX_JIT_LOG` take effect whenever they are set, even to `0` or to an empty value. Unset them to turn them off.

### `RAX_NO_JIT`

Disables native code at runtime in a build that contains `smir-jit`. It works for all guests that have native code: x86, AArch64, 32-bit Arm, RISC-V and Hexagon:

```sh
RAX_NO_JIT=1 ./target/release/rax ...
```

Use it to establish an interpreter baseline without rebuilding. It does not remove JIT code from the binary.

### `RAX_JIT_VERIFY`

Compares compiled regions with the interpreter at runtime:

```sh
RAX_JIT_VERIFY=1 ./target/release/rax ...
```

In `rax`, it checks x86 guests on x86-64 hosts and AArch64 guests on both hosts. In `rax-user`, it also checks RV64 and 32-bit Arm programs. X86 guests on AArch64 hosts, RISC-V machines, the 32-bit Arm S3C64xx board and Hexagon guests are not checked. For them, compare a run with `RAX_NO_JIT=1`.

For AArch64 guests, multi-block regions are compared. The inline TLB is off during that comparison, so every access goes through its helper and the inline access path is not checked.

Verification mode is itself scoped: it compares the state projection implemented by that path for regions that are admitted and executed. It is not formal proof and may alter performance substantially.

### `RAX_JIT_NO_CALL`

Ends native regions of x86 guests at guest calls. Without it, a region continues after the call. Only x86-64 hosts obey the variable:

```sh
RAX_JIT_NO_CALL=1 ./target/release/rax ...
```

Use it when isolating helper ABI, call-clobber, or region-admission problems.

### `RAX_JIT_NO_MEM`

Rejects native regions with memory operations. For AArch64 guests the variable works alone:

```sh
RAX_JIT_NO_MEM=1 ./target/release/rax --arch aarch64 ...
```

For x86 guests on x86-64 hosts it works only together with `RAX_JIT_NO_CALL`:

```sh
RAX_JIT_NO_CALL=1 RAX_JIT_NO_MEM=1 ./target/release/rax --arch x86-64 --backend emulator ...
```

X86 guests on AArch64 hosts and all other guests ignore it.

Use it to distinguish register/flag lowering from guest-memory helper behavior.

### `RAX_A64_JIT_HOT_THRESHOLD`

Sets how often an AArch64 guest reaches a possible region entry before the code there is compiled. The default is 16, and 1 compiles at the first arrival:

```sh
RAX_A64_JIT_HOT_THRESHOLD=1 ./target/release/rax ...
```

### `RAX_RV_JIT_HOT_THRESHOLD` and `RAX_A32_JIT_HOT_THRESHOLD`

Set the same kind of threshold for RV64 and 32-bit Arm programs in `rax-user`. The defaults are 32 for backward jumps in RV64 code and 8 for 32-bit Arm code:

```sh
RAX_RV_JIT_HOT_THRESHOLD=1 ./target/release/rax-user ...
RAX_A32_JIT_HOT_THRESHOLD=1 ./target/release/rax-user ...
```

### `RAX_JIT_LOG`

Prints one line to stderr for each hot entry of an x86 guest, with its address and whether a region was compiled:

```sh
RAX_JIT_LOG=1 ./target/release/rax --arch x86-64 --backend emulator ...
```

### `RAX_JIT_STATS`

Counts what each AArch64 guest CPU did and prints the report to stderr when the CPU is destroyed, so the VM has to exit cleanly:

```sh
RAX_JIT_STATS=1 ./target/release/rax --arch aarch64 ...
```

Every line starts with `jit-stats:`. The report gives the instructions that ran in native code and those that were interpreted, by cause; the instruction words that most often kept code from being compiled; the compiled, reused, and rejected regions; the inline TLB fills and flushes; and the host time spent waiting, compiling, in native code, between regions, and interpreting. A run with counters is slower than one without, so do not time it.

These controls are not equivalent to Cargo features. `RAX_NO_JIT=1` changes runtime promotion; `--no-default-features --features all-guests,all-personalities` omits the native tier from the build.

## AArch64 store watch

`RAX_WATCH` takes a hexadecimal guest physical address. On AArch64 machines of the
software backend, `rax` then logs the address and data of every guest store that
touches the eight bytes from there. The messages have the level `debug`:

```sh
RAX_WATCH=0x9000000 RUST_LOG=debug ./target/release/rax --arch aarch64 --backend emulator ...
```

The machine [steps exactly](../development/retirement-errors/README.md#internal-accounting-contract)
while the variable is set, so it runs much slower. `RAX_TRACE_REG`, which should
log changes of one register, has the same cost but currently logs nothing in `rax`.

## Linux process execution and validation

`RAX_NO_JIT` also gives an interpreter baseline for `rax-user`, for every
guest architecture. This includes i386 code, which otherwise runs natively
when it is hot. The RV64 process JIT is on by default, so `--riscv-jit`
changes nothing.

`TMPDIR` selects the host temporary namespace used by emulated System V and
POSIX IPC, macOS abstract Unix sockets, and the emulated inotify hub. Processes
that must share those objects need the same namespace. The fixture runner
allocates a private `TMPDIR` for each run so unrelated cases do not share it.

`RAX_USER_DOCKER_ORACLE` is a presence switch used only by the ignored
`user_linux` live Docker comparison. Without it, that test reports `NOT RUN`
even with `--include-ignored`; setting it also requires a usable Docker daemon
and the three-architecture execution setup. The ordinary recorded-result
comparisons do not need Docker.

```sh
RAX_USER_DOCKER_ORACLE=1 cargo test --release --locked --no-default-features --features all-guests,all-personalities \
    --features smir-jit --test user_linux -- --ignored --nocapture
```

`--seed` controls `AT_RANDOM` and `getrandom` bytes; it does not make host
timing or all process scheduling deterministic. See [Linux programs](../getting-started/linux-programs.md).

## Machine-selection control

### `RAX_MACHINE`

For RV64, `RAX_MACHINE=riscv-virt` selects the firmware platform used to
[boot Linux through OpenSBI](../architecture/riscv/README.md#linux-through-opensbi).

The variable accepts these values:

| Architecture | Value | Machine |
|---|---|---|
| `riscv64` | `riscv-virt` | RISC-V platform with OpenSBI firmware |
| `riscv64` | `gsc` | [Google security chip](../hardware/google-gsc/HANDOVER.md) |
| `armv5tej` | `integratorcp` or `integrator_cp` | Integrator/CP |
| `armv7a` | `s5l8900` | Apple S5L8900 |

Any other value selects the default machine of the architecture without a message.
[`--arm-board`](command-line.md#32-bit-arm-controls) has priority over the variable.

```sh
RAX_MACHINE=s5l8900 ./target/release/rax --arch armv7a ...
```

Treat this as a specialist development interface, not a general substitute for `--arch`. The selected machine still requires a compatible image, ISA mode, load/entry state, and devices. Record it in reproduction instructions because omitting it can select a different machine path.

## `run.sh` overrides

The root `run.sh` helper reads the following variables before launching the software x86 Linux baseline.

### `RAX_KERNEL`

Kernel path. Default:

```text
linux/vmlinux
```

If that file is missing, the script uses `linux/vmlinux-6.17.0-8-generic` when it exists.

Example:

```sh
RAX_KERNEL=/tmp/linux/vmlinux ./run.sh
```

### `RAX_INITRD`

Initramfs path. Default:

```text
guests/initrd/initrd.cpio.gz
```

The script always passes an initramfs. An empty value selects the default, and the script stops if the file does not exist. To boot without an initramfs, run `rax` directly.

### `RAX_ARCH`

Guest architecture passed to the CLI. Default:

```text
x86-64
```

### `RAX_BACKEND`

Backend passed to the CLI. Default:

```text
emulator
```

### `RAX_MEMORY`

Guest memory passed to the CLI. Default:

```text
512M
```

### `RAX_CMDLINE`

Overrides the helper’s known x86 software-boot kernel command line.

Example:

```sh
RAX_KERNEL=linux/vmlinux \
RAX_INITRD=guests/initrd/initrd.cpio.gz \
RAX_ARCH=x86-64 \
RAX_BACKEND=emulator \
RAX_MEMORY=1G \
RAX_CMDLINE='console=ttyS0 earlyprintk=serial,ttyS0,115200 nokaslr' \
./run.sh
```

The helper variables are script inputs. They are not automatically read by a direct `./target/release/rax` invocation.

## Compiler and performance controls

### `RUSTFLAGS`

Sets the Rust compiler flags and replaces those in `.cargo/config.toml`. On an x86-64 host this drops `-C target-cpu=x86-64-v3` unless you repeat it. Common local examples:

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release
RUSTFLAGS='-C target-cpu=x86-64-v3' cargo test --release
```

This can change instruction selection, performance, host compatibility, code generation, and therefore test behavior. Include it in benchmark and bug reports.

### `PGO_TARGET_CPU`

Controls the CPU target used by the repository PGO flow. The script defaults to `native`; use an explicit baseline when the output must run elsewhere:

```sh
PGO_TARGET_CPU=x86-64-v3 make pgo
```

Record the training workload and final target CPU. PGO artifacts cannot be compared meaningfully without them.

### `PGO_TMPDIR` and `TMPDIR`

The PGO script creates its private working directory under `PGO_TMPDIR`, falling back to `TMPDIR` and then `/tmp`:

```sh
PGO_TMPDIR="$HOME/.cache/rax-pgo" make pgo
```

The selected parent must permit creation of a user-owned mode-`0700` temporary directory. The script validates ownership and permissions before placing raw profiles there. `PGO_TMPDIR` is the project-specific override; `TMPDIR` is the conventional process fallback.

### `LINUX_VERSION`

Overrides the Linux tag fetched by `make linux`; the current Makefile default is `v6.12`:

```sh
make clean-linux
make linux LINUX_VERSION=v6.6
```

The version applies only when there is no clone yet, so an existing clone keeps its tag. `make clean-linux` removes the clone and `linux/vmlinux`. The output path remains `linux/vmlinux`. A different kernel version can expose a different software-CPU or platform surface, so include the tag in boot reports.

## Microkernel build and runner controls

The `guests/microkernel/` package is independent of the root Cargo workspace and has its own Makefile/scripts.

### `RAX_BIN`

Selects the `rax` executable used by the microkernel runner. A relative path
starts at the repository root:

```sh
RAX_BIN=target/release/rax make -C guests/microkernel run
```

### `FORCE_BUILD`

Forces rebuild behavior in the microkernel scripts where supported:

```sh
FORCE_BUILD=1 make -C guests/microkernel run
```

### `MEM`

Controls the memory argument used by the microkernel runner:

```sh
MEM=256M make -C guests/microkernel run
```

This name is specific to the microkernel tooling; it is not the root VM CLI’s environment interface.

### `OBJCOPY`

Selects the object-copy tool when constructing flat or architecture-specific artifacts:

```sh
OBJCOPY=llvm-objcopy make -C guests/microkernel
```

### `SDE_PATH`

Selects the directory containing `sde64` for the hosted x86 comparison:

```sh
SDE_PATH=/opt/sde make -C guests/microkernel test-sde
```

The microkernel Makefile runs an `sde64` from `PATH` first. It uses `$SDE_PATH/sde64` only when there is none on `PATH`. Intel SDE is external and is not downloaded by the root build.

## Variables versus CLI/TOML

Use this priority when choosing a control surface:

1. Use CLI for a one-off, visible VM invocation.
2. Use TOML for persistent guest/machine configuration.
3. Use `run.sh` variables only when invoking `run.sh`.
4. Use runtime developer variables for targeted diagnostics.
5. Use build variables for compiler/PGO/microkernel tooling.

Do not place secrets in these variables merely because they are not command-line flags. They may appear in process environments, shell history, CI logs, crash reports, or diagnostic output.

## Reproduction template

Include only the variables that were actually set:

```text
RUST_LOG=
RUSTFLAGS=
RAX_NO_JIT=
RAX_JIT_VERIFY=
RAX_JIT_NO_CALL=
RAX_JIT_NO_MEM=
RAX_A64_JIT_HOT_THRESHOLD=
RAX_RV_JIT_HOT_THRESHOLD=
RAX_A32_JIT_HOT_THRESHOLD=
RAX_JIT_LOG=
RAX_JIT_STATS=
RAX_USER_DOCKER_ORACLE=
RAX_MACHINE=
RAX_KERNEL=
RAX_INITRD=
RAX_ARCH=
RAX_BACKEND=
RAX_MEMORY=
RAX_CMDLINE=
PGO_TARGET_CPU=
PGO_TMPDIR=
TMPDIR=
LINUX_VERSION=
RAX_BIN=
FORCE_BUILD=
MEM=
OBJCOPY=
SDE_PATH=
```

An unset variable and an explicitly empty variable can have different shell/script effects; preserve that distinction.

## Related pages

- [Command-line reference](command-line.md)
- [TOML configuration](configuration.md)
- [Cargo features](build-features.md)
- [Performance](../operations/performance.md)
- [Microkernel](../development/microkernel.md)
