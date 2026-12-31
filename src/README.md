# Source layout

This page describes the current implementation. The
[workspace guide](../docs/architecture/workspace.md) defines ownership
and dependency rules for the engine packages.

[`rax-core`](../crates/core/src/lib.rs) owns the implementations exposed
through `rax::error`, `rax::codec`, `rax::vm::{sync, timing}` and `rax::host::time`.
[`rax-config`](../crates/config/src/lib.rs) defines profiles, checkpoint
settings and storage attachments. [`rax-vm`](../crates/vm/src/config/) resolves input sources.
[`rax-contracts`](../crates/contracts/src/lib.rs) defines `backend::Vm`, `vm::vcpu::VCpu`, board commands, execution events and
retirement accounting through `vm::vcpu` and checkpoint exclusion through
`backend::CheckpointBoundary`. Its [backend records](../crates/contracts/src/backend_context/mod.rs)
are exposed through `vm::snapshot`. With `debug`, it also supplies the
address-space view used by the VM debugger.
[`rax-state`](../crates/state/src/lib.rs) owns guest register files and the
[CPU snapshot](../crates/state/src/snapshot.rs) exposed through `vm::vcpu::state`.
It also owns the [emulator state](../crates/state/src/x86_64/emulator.rs) used by `vm::snapshot`.
[`rax-checkpoint`](../crates/checkpoint/src/lib.rs) supplies the
[publication scope and per-CPU permits](../crates/checkpoint/src/publication/mod.rs) exposed through `vm::memory::checkpoint`, plus
`vm::vcpu::PreparedCheckpointCapture` for source-bound media. Its
resource bindings and compressed records are exposed through `vm::snapshot`.
[`rax-memory`](../crates/memory/src/lib.rs) supplies shared RAM, reservations,
write tracking and memory operations exposed through `vm::memory`, `devices::bus` and
`isa::riscv::memory`.

The [x86-64 model](../crates/isa/x86_64/model/src/lib.rs) supplies register
and descriptor rules for CPU execution and SMIR. SSE and VEX share
[reciprocal estimates](../crates/isa/x86_64/model/src/simd/estimate.rs) and
the host MXCSR settings used by native replay. The
[decoder](../crates/isa/x86_64/src/decode/) shares prefix and LOCK checks
with the instruction metadata API. [Packed register operations](../crates/isa/x86_64/src/simd/)
share host feature detection and scalar fallbacks. The [x86-64 CPU](../crates/isa/x86_64/src/cpu/mod.rs) groups instruction dispatch, register
access, stack and segment handling under `cpu/`. Checkpoint codecs live in
`cpu/checkpoint/` and native execution and its tests live in `cpu/jit/`.
`cpu/invalidation.rs` drops decoded instructions and native regions after code
writes, translation changes and resets.

Arm shares [profiles and decoding](../crates/isa/arm/model/src/lib.rs),
AArch32 arithmetic, Jazelle and XScale state, exception returns and pointer authentication planning
with SMIR. The model also holds the [VFP registers](../crates/isa/arm/model/src/common/vfp.rs)
that AArch32 and Cortex-M share. [Cortex-M](../crates/isa/arm/src/cortex_m/) and
[AArch32 and Thumb execution](../crates/isa/arm/src/aarch32/) live in
`rax-isa-arm` alongside [shared SIMD operations](../crates/isa/arm/src/simd/).
The [AArch64 CPU](../crates/isa/arm/src/aarch64/cpu/) shares that crate with
its [instruction handlers](../crates/isa/arm/src/aarch64/execute/), MMU and
exception helpers. The [AArch64](../crates/backend/emulator/src/arm/aarch64/),
[AArch32](../crates/isa/arm/src/aarch32/adapter/) and
[Cortex-M](../crates/isa/arm/src/cortex_m/adapter/) adapters own their vCPU checkpoints.
[Board runtimes](../crates/backend/emulator/src/arm/boards/) build on the AArch32 adapter.
The [software VM](../crates/backend/src/emulator/mod.rs) selects among them.

For eBPF and SBPF, start with the [instruction model](../crates/isa/ebpf/model/src/lib.rs)
or [direct CPU](../crates/isa/ebpf/src/cpu.rs). The local `isa/ebpf/` module
re-exports the CPU, the [SMIR memory adapters](../crates/isa/ebpf/src/memory/smir/) and
[native execution](../crates/isa/ebpf/src/jit/mod.rs). The `VCpu` adapter
lives in [the software backend](../crates/backend/emulator/src/ebpf.rs).

RISC-V shares its [decoder, scalar and vector operations](../crates/isa/riscv/model/src/lib.rs)
with SMIR. The [native lowerers](../crates/smir/src/lower/cross/riscv/) for both hosts
share a region compiler and a [register layout](../crates/smir/src/abi/riscv/registers.rs).
The [hart](../crates/isa/riscv/src/cpu/mod.rs) owns architectural state,
[instruction handlers](../crates/isa/riscv/src/execute/mod.rs) and
[traps and privileged instructions](../crates/isa/riscv/src/exception/mod.rs).
The [software backend](../crates/backend/emulator/src/riscv/) connects harts
to the shared platform, handles SBI calls and supplies user-mode memory access.

Hexagon splits [packet and processor models](../crates/isa/hexagon/model/src/lib.rs)
from [direct instruction handlers](../crates/isa/hexagon/src/execute/semantics/)
and [packet execution](../crates/isa/hexagon/src/cpu/). Both the CPU and SMIR consume the
model's decoder and packet rules.

The source tree is organized by responsibility rather than by historical
implementation path:

| Directory | Owns |
|---|---|
| `isa/` | Public imports for the five [ISA crates](../crates/isa/) |
| [`crates/vm/src/machine/`](../crates/vm/src/machine/) | Board selection, with boards under `arm/`, `hexagon/`, `riscv/` and `x86_64/`. [rax-platform](../crates/platform/src/) owns the AArch64 virt address map, the device tree writer and PC firmware tables. Exposed as `rax::machine`. |
| `backend/` | Compatibility imports for [software, KVM and HVF virtual machines](../crates/backend/src/) and their [software vCPU adapters](../crates/backend/emulator/src/) |
| `devices/` | Compatibility imports for [device models and buses](../docs/architecture/devices.md) in `rax-devices`, `rax-devices-core`, `rax-devices-arm`, `rax-devices-hexagon` and `rax-devices-pc`. Arm GIC imports remain under `isa::arm::aarch64::gic`. |
| `vm/` | Compatibility imports for the [runtime](../crates/vm/src/runtime/), [snapshots](../crates/vm/src/snapshot/), memory and vCPU contracts |
| [`crates/vm/src/config/`](../crates/vm/src/config/) | Configuration files, defaults, precedence and validation, exposed as `rax::config` |
| `smir/` | Compatibility imports for the [execution context](../crates/smir/interpreter/src/context/), [interpretation](../crates/smir/interpreter/src/interpret/), [x86-64 host lowering and admission](../crates/smir/x86_64/src/), [Arm guest admission](../crates/smir/src/runtime/admission/), [x86-64 admission on AArch64](../crates/smir/src/runtime/admission/x86_64_to_aarch64/mod.rs) and JIT runtime. [rax-smir](../crates/smir/src/) owns the IR, memory, lifters for all five guest families, optimizer, guest ABI layouts, [native code caches](../crates/smir/src/runtime/cache.rs), [x86-64 entry routines](../crates/smir/src/runtime/x86_64/), common lowering code, the x86-64 emitter, [AArch64 host lowering](../crates/smir/src/lower/aarch64/), [Arm guest lowering for x86-64](../crates/smir/src/lower/cross/arm/), native Hexagon packets and executable memory. Tests that need several of these components are in [`tests/suites/smir/components/`](../tests/suites/smir/components/main.rs). |
| [rax-oracle](../crates/oracle/src/) | Stateless instruction decoding and SMIR analysis, exposed as `rax::oracle` |
| [rax-user-core](../crates/user/core/src/) | ELF, Mach-O and PE parsing, guest address spaces, frame arenas, mapping sources and supplied filesystems, descriptor readiness, scheduling, worker tracking, clock, entropy, console and trace services |
| `crates/user/cpu/src/` | AArch32, AArch64, RV64 and x86 user-mode CPU adapters, storage interfaces, GDB server and register codecs |
| `crates/user/darwin/src/` | Darwin process loading, BSD and Mach calls, scheduling and GDB |
| `crates/user/linux/src/` | Linux process loading, syscalls, memory ownership, scheduling and GDB |
| `crates/user/{darwin,linux,windows}/src/abi/` | Darwin and Linux syscall tables, error numbers and type layouts, Windows architecture identifiers and process layouts |
| `crates/user/windows/src/` | Windows process loading, DLL services, registry, scheduling and exception handling |
| `user/` | Compatibility exports |
| [`crates/vm/src/debug/`](../crates/vm/src/debug/) | Interactive debugger protocols, exposed as `rax::debug` |
| `observability/` | Re-exports [memory tracing, execution tracing and profiling](../crates/observability/src/) |
| `host/` | Compatibility imports for [board control](../crates/vm/src/host/), [console and terminal](../crates/host/src/) exports and the host clock (`host::time`) |
| `cli/` | Command line of the `rax` binary: its options, their conversion to a machine configuration, and Ctrl+C |
| `bin/` | The `rax-user`, `rax-recording`, `rax-trace-map` and `rax-isa-oracle` binaries |
| [rax-record](../crates/record/src/) | Reading and writing of [execution recordings](../docs/specifications/rxt/README.md) |
| [rax-digest](../crates/digest/src/), [rax-elf](../crates/elf/src/) | SHA-256 for checkpoints, storage configurations and recordings, and ELF decoding for machine loaders and `rax-user-core` |

The primary collaboration graph is:

```text
cli -> vm/runtime -> machine -> devices
                  -> backend -> isa
                             -> smir
oracle ---------------------> guest models + smir
rax-user -> user::{linux,darwin,windows} -> user::{image,mm,cpu} -> isa
```

Cargo enforces this order. Machines may use a backend during initialization,
but backends cannot import machines or the VM runtime.

Compatibility re-exports in `lib.rs` and thin files under `backend/emulator/`
preserve former public paths during the migration; they own no implementation.
New code should use the canonical directories above.

Device models live in the [device packages](../crates/devices/). Machine
modules wire them but do not duplicate or redistribute them.

The Linux personality's three primary 64-bit ABIs share subsystem handlers;
`crates/user/linux/src/syscall/compat/` owns the i386 and ARM EABI conversions and
rejects calls without a supported 32-bit layout. These process APIs do not construct a
machine or expose the complete personality through the C engine ABI.
