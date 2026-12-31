[← Documentation home](../../README.md)

# Building and Cargo features

This page describes the supported build shapes, their host dependencies, and the facilities each build actually contains.

## Prerequisites

The root package uses Rust edition 2024. Install a current stable Rust toolchain for ordinary builds. Some repository tooling—most notably the four-architecture microkernel—requires nightly Rust with `rust-src`; that requirement does not apply to the normal `rax` binary.

General prerequisites:

- Git and Cargo.
- A 64-bit Linux or macOS host for VM consoles, KVM, HVF, and the JIT paths that CI tests.
- A C toolchain and architecture-specific cross-tools for selected differential suites.
- KVM access for hardware-backed x86-64 execution and KVM differential tests.
- Apple code signing and the supplied entitlement for Hypervisor.framework.

Windows hosts are supported for `rax-user` with [Windows programs](../architecture/user-mode/windows.md) and for the [C API](../embedding.md). CI tests `rax-user` on Windows x64 and the C API on Windows x64 and ARM64. It does not run the full ISA and JIT suite on Windows.

## Build shapes

### Portable software interpreter

```sh
cargo build --release --no-default-features --features all-guests,all-personalities
```

This omits the default `kvm` and `smir-jit` features. It is the least host-dependent way to build the command-line emulator and is the appropriate build for the bundled AArch64 quick start.

### Software interpreter plus native JIT

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,smir-jit
```

Use this on a supported Unix x86-64 or AArch64 host when hardware virtualization is not required but native SMIR execution is.

### Default build

```sh
cargo build --release
```

The root package currently defines these default features:

```toml
default = ["all-guests", "all-personalities", "kvm", "smir-jit"]
```

On Linux this includes the KVM dependencies and the SMIR JIT. The presence of the `kvm` feature does not guarantee that `/dev/kvm` exists or is accessible at runtime.

### Hardware virtualization on macOS

```sh
cargo build --release --features hvf
codesign -s - -f --entitlements tools/build/macos/rax.entitlements target/release/rax
```

The binary must be signed again after it changes. On Apple Silicon, AArch64 guests can use `--backend hvf`; the default backend for non-x86 guests remains the software emulator unless explicitly overridden. On Intel macOS, HVF is the default backend for x86-64 guests, so a build without `hvf` needs `--backend emulator`.

### Observability build

```sh
cargo build --release --features trace,debug,profiling
```

This enables the implementation behind:

- `--trace`;
- `--gdb`, `--wait-gdb`, and GDB packet tracing;
- `--profile`, JSON profile output, and live profile intervals.

The CLI options are parsed by the normal binary, but their useful behavior depends on the matching feature. Build the feature before documenting or testing the facility. `--trace` and `--profile` record only x86-64 guests on the software backend; see [Observability and debugging](../operations/observability.md#backend-capability-matrix).

### Complete development build

```sh
cargo build --release --features trace,debug,profiling,x86_64-suite
```

`x86_64-suite` enables the maintained x86-64 instruction test aggregate, three QEMU comparisons, and three inventories. It is not needed to boot a guest.

## Host tuning

The checked-in `.cargo/config.toml` sets the following Rust flag on x86-64 hosts:

```toml
[target.'cfg(target_arch = "x86_64")']
rustflags = ["-C", "target-cpu=x86-64-v3"]
```

This selects an x86-64-v3 baseline rather than the oldest x86-64 baseline. It allows LLVM to use AVX2, BMI2, FMA, POPCNT, LZCNT, and related instructions. A resulting binary is therefore not suitable for pre-v3 x86-64 CPUs.

For a local throughput build tied to one host:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Do not publish numbers from that binary as portable performance. It may execute instructions unavailable on another host.

## Release profile

The root release profile uses:

- fat LTO;
- one codegen unit;
- `panic = "unwind"`;
- stripped output, except for `rax-capi`, which uses `strip = "none"` and is stripped later by the SDK packaging;
- optimization level 3 for build dependencies.

Unwinding is retained because the stable C ABI catches internal panics and converts them to `RAX_ERR_INTERNAL`. Changing the root release profile to `panic = "abort"` would invalidate that ABI contract.

## Make targets

```sh
make build          # cargo build --release
make build-debug    # cargo build
make test-quick     # cargo test --release
make test           # release tests + x86_64-suite + ignored tests
make bench          # host-native bench_loop, bench_mem and bench_jit
make pgo            # profile-guided, host-tuned release build
make linux          # fetch and build an uncompressed Linux kernel for the build host
make run-linux      # invoke run.sh, which boots an x86-64 kernel
make microkernel    # build all four bare-metal microkernels
make test-microkernel
```

`make linux` builds for the architecture of the build host, but `run.sh` needs an x86-64 kernel. On any other host, set `ARCH=x86_64` and `CROSS_COMPILE` for `make linux`.

The PGO target is explicitly host-tuned by default. Set `PGO_TARGET_CPU=x86-64-v3` when a more portable PGO artifact is required.

## Building Linux process emulation

`rax-user` is a root-package binary that needs at least one `user-*` feature.
Use `user-linux` alone to [leave out the other personalities](../reference/build-features.md#root-package):

```sh
cargo build --release --locked --no-default-features --features all-guests,all-personalities --bin rax-user
# Include eligible x86-64, i386, AArch64, Arm EABI, and RV64 native regions.
cargo build --release --locked --no-default-features --features all-guests,all-personalities,smir-jit --bin rax-user
```

It runs Linux ELF programs on Linux or macOS and selects the ABI from the ELF
header. Compatible Linux interpreters and libraries installed on the host
are available by default. `--sysroot` supplies an optional filesystem overlay.
The primary ABIs are x86-64, AArch64, and RV64; i386 and Arm EABI compatibility
is partial. A build with `smir-jit` can use native code for all of them.
KVM/HVF, a kernel image, and machine configuration are not part of this
execution path. See [Linux programs](linux-programs.md).

## Building the C API

```sh
cargo build -p rax-capi --release
```

The workspace contains the `capi` member. [Workspace and test discovery](#workspace-and-test-discovery) lists the directories that it excludes.

See [Embedding rax](../embedding.md) and [`capi/README.md`](../../capi/README.md).

## Common build failures

### KVM dependencies on an unsuitable host

Use the software-only build:

```sh
cargo build --release --no-default-features --features all-guests,all-personalities
```

### Hypervisor entitlement failure

Re-run `codesign` after the final build. Signing a binary and rebuilding it invalidates the signature on the new file.

### Microkernel requests unstable `build-std`

Install nightly and `rust-src`:

```sh
rustup toolchain install nightly
rustup component add rust-src --toolchain nightly
```

Also provide `llvm-objcopy` or `objcopy`.

### Feature appears accepted but facility is inert or unavailable

Confirm the compiled feature set. CLI parsing alone is not evidence that `trace`, `debug`, or `profiling` code was included.

## Root feature reference

The root manifest currently declares:

| Feature | Default | Build effect | Runtime/validation note |
|---|---:|---|---|
| `all-guests` | yes | Includes the CPUs and lifters of all five guest families, and the boards of all but eBPF, which has none. | Select single ones with `guest-x86_64`, `guest-arm`, `guest-riscv`, `guest-hexagon` or `guest-ebpf`. |
| `all-personalities` | yes | Includes Linux, macOS and Windows user mode with the guests each supports. | Select single ones with `user-linux`, `user-darwin` or `user-windows`. |
| `vm` | yes, through the guests | Includes virtual machines, SMIR and the instruction oracle. | On its own it rejects every machine. [Cargo features](../reference/build-features.md) lists what each selection contains. |
| `user` | yes, through the personalities | Includes the `rax-user` executable. | On its own it runs no program. |
| `recording` | yes, through `vm` and `user` | Includes execution recordings and the `rax-recording` executable. | See [execution recordings](../operations/observability.md#execution-recordings). |
| `kvm` | yes | Enables `guest-x86_64` on every host, and `kvm-bindings` and `kvm-ioctls` on Linux targets. | A selective build with this feature always contains the x86-64 guest. The usable path is Linux/x86-64 and still requires `/dev/kvm`; a compiled feature is not evidence that KVM ran. |
| `smir-jit` | yes | Includes the W^X executable-memory runtimes for Unix and Windows, native lowerers, and vCPU integration for supported host/guest paths. | Admission is partial and fail-safe; `RAX_NO_JIT=1` disables native execution for every guest family at runtime. CI runs the full JIT suites on Linux x86-64, Linux AArch64, and Apple Silicon macOS. The Intel macOS lanes omit this feature. |
| `hvf` | no | Includes Hypervisor.framework support. | Requires macOS, a valid host/guest combination, and entitlement signing. Apple Silicon also needs an explicit `--backend hvf`. Intel macOS selects HVF by default for x86-64 guests. |
| `trace` | no | Includes SDE-style instruction trace support. | `--trace` records only x86-64 guests on the software backend. For other guests and backends the file stays empty. |
| `debug` | no | Includes the GDB Remote Serial Protocol server. | `--gdb`, `--wait-gdb`, and packet tracing require this code. |
| `profiling` | no | Includes per-mnemonic profiling and JSON output. | Counts only x86-64 guests on the software backend. The runtime reports a feature error when profiling is requested from a build without it. |
| `x86_64-suite` | no | Includes the x86-64 instruction aggregate, the APX, EVEX, and unimplemented-instruction QEMU comparisons, and three x86-64 inventories. | Test/build feature, not a guest capability switch. Without it Cargo refuses `--test x86_64` and leaves that target out of a broad `cargo test`. The three comparisons and three inventories run no tests and pass. |
| `x86-suite` | no | Alias that enables `x86_64-suite`. | Retained for compatibility. |

Useful explicit combinations:

```sh
# Software interpreter only.
cargo build --release --no-default-features --features all-guests,all-personalities

# Software interpreter + native tier.
cargo build --release --no-default-features --features all-guests,all-personalities,smir-jit

# Linux KVM without the native tier.
cargo build --release --no-default-features --features all-guests,all-personalities,kvm

# Full interactive software tooling, no KVM.
cargo build --release --no-default-features --features all-guests,all-personalities \
  --features smir-jit,trace,debug,profiling

# Run the x86-64 instruction aggregate.
cargo test --features x86_64-suite --test x86_64
```

## Workspace and test discovery

Default builds select `rax` and the engine crates. Select the SDK separately with
`-p rax-capi`. The following directories remain outside the workspace.

```text
guests/microkernel
tools/generators/arm/asl-parser/asl-parser-rs
vendor/vm-memory
_ref
```

The microkernel and the ASL parser have their own build targets or scripts.
`vendor/vm-memory` is a patched copy of a dependency. `_ref` is reserved for
local reference files and is not in the repository.

The package sets `autotests = false`. Integration tests are therefore registered explicitly in `Cargo.toml`; a `.rs` file under `tests/` is not automatically an independently runnable Cargo target. See [Test target map](../development/testing/README.md).

## Release profile and ABI consequence

The release profile uses fat LTO, one codegen unit, stripped output, and `panic = "unwind"`; build dependencies use optimization level 3. `rax-capi` is the exception for stripping: it is built with `strip = "none"`. Unwinding is intentional: the C ABI wraps entry points in panic containment and promises to convert an internal panic to `RAX_ERR_INTERNAL`. Switching the release profile to `panic = "abort"` breaks that promise.

## Dependency and host notes

KVM dependencies are target-gated to Linux. Raw terminal mode exists only on Unix hosts. Interrupt handling and the executable-memory runtime used by the native tier have Unix and Windows implementations. [Prerequisites](#prerequisites) describes what is supported on Windows hosts.

For the current native and cross-build matrix, inspect `.github/workflows/README.md` and the workflow YAML. A successful cross-compile does not establish runtime behavior for terminal control, signals, executable memory, hypervisor APIs, or external oracle programs.

## Reproducible build record

For a binary or benchmark intended to be compared, record:

```text
rax commit:
rustc -Vv:
cargo -V:
host OS/kernel:
host CPU:
Cargo command:
Cargo features:
RUSTFLAGS:
PGO workload and PGO_TARGET_CPU, if any:
binary SHA-256:
```

## Related pages

- [Getting started](overview.md)
- [Performance](../operations/performance.md)
- [Test target map](../development/testing/README.md)
- [Embedding](../embedding.md)
- [Troubleshooting](../troubleshooting.md)
