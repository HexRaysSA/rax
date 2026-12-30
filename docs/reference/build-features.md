[← Documentation home](../../README.md)

# Cargo features and build profiles

This is the exact root-package feature reference. For procedural setup, prerequisites, Make targets, PGO, and common failures, see [Building](../getting-started/building.md).

## Root package

By default, `rax` enables `all-guests`, `all-personalities`, `kvm` and
`smir-jit`. Use `-p rax --lib` for a selective build. Without `-p`, Cargo
builds the workspace default members, including the individual engines.

```sh
cargo build -p rax --lib --no-default-features
cargo build -p rax --lib --no-default-features --features guest-ebpf
cargo build -p rax --lib --no-default-features --features user-linux
```

Selectors add capabilities. Omitting every selector leaves the common
library without guest execution or process personalities.

| Feature | Enabled execution |
|---|---|
| `guest-x86_64` | x86-64 and compatibility modes |
| `guest-arm` | AArch64, AArch32, Thumb and Cortex-M |
| `guest-riscv` | RISC-V |
| `guest-hexagon` | Qualcomm Hexagon |
| `guest-ebpf` | eBPF and Solana SBPF |
| `user-linux` | Linux with x86-64, Arm and RISC-V |
| `user-darwin` | Darwin with x86-64 and Arm |
| `user-windows` | Windows with x86-64 and Arm |
| `all-guests` | All five families |
| `all-personalities` | All three process personalities |

Each guest selector enables `vm`, which adds the VM, SMIR and oracle interfaces
and the `rax` and `rax-isa-oracle` executables. `vm` alone includes no guest,
and every request for guest code fails with an error. Each personality enables
the `user` marker, which adds the `rax-user` executable. `rax-user` exits with
126 and names the missing feature when a program needs another personality. Both
`vm` and `user` enable `recording`, which adds the `rax-recording` executable.

```sh
cargo build -p rax --no-default-features --features guest-riscv --bin rax
cargo build -p rax --no-default-features --features user-linux --bin rax-user
```

Integration tests and examples declare the selectors they need in
`required-features`, so `--all-targets` works with any selection.

Each guest selector also reaches `rax-smir`, `rax-oracle` and the guest's model
crate. It compiles the instruction decoder, the lifter, the lowerers for other
hosts and native admission. The x86-64, Arm, RISC-V and Hexagon selectors
reach `rax-vm` and `rax-backend` too, for the boards and boot loaders.
`guest-ebpf` has no board, so it selects only the software adapter in
`rax-backend-emulator`. SMIR keeps the operand types of all five guests, so a
saved or handwritten operation has the same Rust type in every build.
`rax-smir` and `rax-oracle` accept all five selectors directly.

```sh
cargo check -p rax-oracle --no-default-features --features guest-riscv
```

The oracle reports an excluded guest as an error that names the missing
feature. The Arm, eBPF, Hexagon and RISC-V model crates call the selector
`decoder`. The x86-64 model crate has no selector, because the x86-64 decoder
is in `rax-isa-x86_64`.

The [C SDK](../../capi/README.md#optional-cargo-features) uses the same
selectors. Its default build keeps the interpreter and all
guest and personality selectors enabled.

`autotests = false` means Cargo integration targets are the explicit `[[test]]` entries in `Cargo.toml`. Adding a `.rs` file under `tests/` does not automatically make it a standalone target.

The root enables `rax-isa-ebpf/smir` for flat and segmented SMIR memory.
The direct eBPF engine builds separately without this feature. With
`smir-jit`, the root also enables `rax-isa-ebpf/smir-jit`, which runs eBPF
and SBPF programs as native code.

The root, `rax-backend` and `rax-backend-emulator` enable `rax-isa-arm/vcpu` for
the AArch32 and Cortex-M implementations of `VCpu`. The user-mode crates build without this
feature when compiled on their own.

The root enables `rax-model-arm/cli` for Arm profile arguments and `rax-core/cli` to preserve command-line parsing for
`ClockMode`. Building `rax-core` alone leaves out the CLI dependency.

## Feature matrix

| Feature | Default | Adds to the build | Does not establish |
|---|---:|---|---|
| `default` | — | all guests and personalities, `kvm` and `smir-jit` | a portable host-independent build; use `--no-default-features --features all-guests,all-personalities` when either backend must be omitted |
| `kvm` | yes | `guest-x86_64`, Linux-target KVM bindings, ioctls, backend code, and x86 hardware-backed execution paths | usable `/dev/kvm`, permission, virtualization firmware settings, guest compatibility, or instruction-level observability |
| `smir-jit` | yes | Executable mappings on Unix and Windows, hot-region integration, SMIR native lowerers for admitted host/guest combinations | that a region promoted, that every SMIR operation is lowerable, or that native execution is faster for a given workload |
| `hvf` | no | Hypervisor.framework backend code | entitlement signing, runtime availability, or support for every host/guest architecture pair |
| `trace` | no | instruction trace of x86-64 guests on the software backend | a trace of other guests or of KVM/HVF execution |
| `debug` | no | GDB Remote Serial Protocol server | correctness of every GDB packet or [stepping support](#observability) for every guest and backend |
| `profiling` | no | per-mnemonic counters, live output, and JSON export for x86-64 guests on the software backend | host performance measurement, or counts for other guests or for KVM/HVF execution |
| `x86_64-suite` | no | [x86-64 instruction test aggregate](#x86-64-instruction-test-aggregate), three QEMU comparisons and three x86-64 inventories. Without the feature, Cargo refuses `--test x86_64`, and a broad test run leaves the aggregate out. The other six targets run zero tests and pass. | production runtime capability; this is a test-selection feature |
| `x86-suite` | no | compatibility alias for `x86_64-suite` | an independent test corpus |

## Recommended combinations

### Portable baseline

```sh
cargo build --release --no-default-features --features all-guests,all-personalities
```

This builds the software engines and command-line tools without KVM or
the native tier. To build just the VM executable for the bundled AArch64
guest, omit the process personalities.

```sh
cargo build -p rax --release --no-default-features --features all-guests --bin rax
```

### Software execution plus native SMIR

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,smir-jit
```

Use on a Unix or Windows host with an x86-64 or AArch64 CPU. JIT admission remains guest-, operation-, state-, and host-feature-dependent.

The AArch64 emitter in `rax-smir` builds independently of executable memory.
The root package uses `rax-smir/test-instrumentation` in its development
dependencies to test lowering with individual host features enabled or disabled.
Root tests also enable `rax-isa-arm/test-instrumentation` to seed counters and
processor identity and observe cached code lifetime. Neither test feature
selects a guest or enables the JIT.

### Linux KVM without native JIT

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,kvm
```

This selects the hardware backend without including the `smir-jit` default feature.

### Default Linux development build

```sh
cargo build --release
```

The root defaults enable all guests and personalities plus `kvm` and
`smir-jit`. Host target gates determine whether KVM dependencies and code
are active.

### macOS HVF build

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,hvf
codesign -s - -f --entitlements tools/build/macos/rax.entitlements target/release/rax
```

Add `smir-jit` if both the native tier and HVF are desired:

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,hvf,smir-jit
```

### Software observability build

```sh
cargo build --release --no-default-features --features all-guests,all-personalities \
    --features smir-jit,trace,debug,profiling
```

Remove `smir-jit` when debugging the interpreter or when a native region would complicate reproduction.

### x86-64 instruction test aggregate

```sh
cargo test --release --features x86_64-suite --test x86_64
```

The compatibility spelling is:

```sh
cargo test --release --features x86-suite --test x86_64
```

Use the canonical `x86_64-suite` name in new documentation and automation.

## Target and host gating

Cargo features are only one layer. Availability can also depend on `cfg` conditions and runtime probes.

### KVM

The KVM crates are target dependencies for Linux. The useful runtime path further requires x86-64 hardware virtualization and `/dev/kvm`. A Linux build on another architecture or a container without device access can compile a different subset than the prose suggests.

### HVF

HVF is a macOS backend. The host architecture constrains the guest path. Apple Silicon is the established AArch64 hardware-assisted route; Intel macOS uses the x86-oriented route. The executable must carry the hypervisor entitlement.

### SMIR JIT

The runtime provides W^X mappings on Unix and Windows, with native lowering on x86-64 and AArch64 hosts. Admission is fail-safe: unsupported register, flag, memory, call, width, feature, or control-flow contracts leave execution in the interpreter. The exact eligible set differs by host/guest combination.

### Observability

Trace and profiling cover only x86-64 guests on the software backend. GDB can stop every guest and read its registers and memory. Single-step and breakpoints work only for x86-64 and Hexagon guests on the software backend. Intel HVF also supports single-step. Automatic snapshots by instruction count need a software CPU. See the [backend capability matrix](../operations/observability.md#backend-capability-matrix).

A compiled feature does not turn a hardware backend into an interpreter-equivalent event source.

## Release profile

The root release profile is:

```toml
[profile.release]
lto = "fat"
codegen-units = 1
panic = "unwind"
strip = true

[profile.release.build-override]
opt-level = 3
```

`rax-capi` overrides this with `strip = "none"`, because SDK packaging separates the debug information itself.

`panic = "unwind"` is part of the C ABI safety contract. `rax-capi` catches engine panics and reports `RAX_ERR_INTERNAL`; a root release profile that aborts would prevent containment.

## x86-64 compiler baseline

The checked-in Cargo configuration applies:

```toml
[target.'cfg(target_arch = "x86_64")']
rustflags = ["-C", "target-cpu=x86-64-v3"]
```

This permits an x86-64-v3 instruction baseline. It is not suitable for older x86-64 CPUs. A local host-native build can use:

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release
```

A host-native artifact is not portable and must not be used for an unlabeled benchmark comparison.

## Workspace relationship

The root workspace has the following members.

```text
.                         rax (default)
crates/backend            rax-backend (default)
crates/backend/emulator   rax-backend-emulator (default)
crates/checkpoint         rax-checkpoint (default)
crates/config             rax-config (default)
crates/contracts          rax-contracts (default)
crates/core               rax-core (default)
crates/devices            rax-devices (default)
crates/devices/arm        rax-devices-arm (default)
crates/devices/core       rax-devices-core (default)
crates/devices/hexagon    rax-devices-hexagon (default)
crates/devices/pc         rax-devices-pc (default)
crates/digest             rax-digest (default)
crates/elf                rax-elf (default)
crates/host               rax-host (default)
crates/isa/arm            rax-isa-arm (default)
crates/isa/arm/model      rax-model-arm (default)
crates/isa/ebpf           rax-isa-ebpf (default)
crates/isa/ebpf/model     rax-model-ebpf (default)
crates/isa/hexagon        rax-isa-hexagon (default)
crates/isa/hexagon/model  rax-model-hexagon (default)
crates/isa/riscv          rax-isa-riscv (default)
crates/isa/riscv/model    rax-model-riscv (default)
crates/isa/x86_64         rax-isa-x86_64 (default)
crates/isa/x86_64/model   rax-model-x86_64 (default)
crates/memory             rax-memory (default)
crates/observability      rax-observability (default)
crates/oracle             rax-oracle (default)
crates/platform           rax-platform (default)
crates/record             rax-record (default)
crates/smir               rax-smir (default)
crates/smir/interpreter   rax-smir-interpreter (default)
crates/smir/x86_64        rax-smir-x86_64 (default)
crates/state              rax-state (default)
crates/user/core          rax-user-core (default)
crates/user/cpu           rax-user-cpu (default)
crates/user/darwin        rax-user-darwin (default)
crates/user/linux         rax-user-linux (default)
crates/user/windows       rax-user-windows (default)
crates/vm                 rax-vm (default)
capi                      rax-capi
```

The excluded packages and directories include

```text
guests/microkernel
tools/generators/arm/asl-parser/asl-parser-rs
_ref
vendor/vm-memory
```

Use `--workspace` to build the root package, all engine crates and the
C API together. The microkernel and excluded tools build separately.

```sh
cargo build --workspace --release
```

## C API features

The [SDK](../../capi/README.md#optional-cargo-features) accepts the
[root selectors](#root-package) and omits unselected CPUs, decoders and OS
personalities. It exports the same symbols in every build. Valid requests for an
excluded guest return `RAX_ERR_UNSUPPORTED`. The following features
add optional engine code.

| C API feature | Effect |
|---|---|
| `jit` | native hot-block JIT support exposed to the embedding library |
| `kvm` | builds the KVM code, but the C backend selector offers only the software emulator |
| `hvf` | builds the Hypervisor.framework code, but the C backend selector offers only the software emulator |
| `trace` | builds the engine's x86-64 instruction trace, but the C API has no call to start it |

Example:

```sh
cargo build -p rax-capi --release --features jit
```

Do not assume root feature names and C API feature names are identical: root uses `smir-jit`; the C API forwards it as `jit`.

## Test-feature discipline

When reporting a test result, include the feature set. Examples:

```text
cargo test --release
cargo test --release --all-features
cargo test --release --features x86_64-suite --test x86_64
cargo test --release --no-default-features --features all-guests,all-personalities --test arm
```

Those commands do not select the same code. A passing default-feature test run is not evidence about `--no-default-features --features all-guests,all-personalities`, and vice versa.

## Related pages

- [Building](../getting-started/building.md)
- [Environment variables](environment-variables.md)
- [Verification model](../development/verification.md)
- [Performance](../operations/performance.md)
- [Embedding](../embedding.md)
