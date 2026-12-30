[← Documentation home](../../README.md)

# Workspace boundaries

The [root manifest](../../Cargo.toml) selects resolver 3 and lists default
members explicitly. The root package owns the CLI and public Rust imports.
The engine packages under [crates/](../../crates/) own virtual machines, CPU
execution, devices, SMIR, static analysis, process personalities and their
shared services.

[`rax-vm`](../../crates/vm/src/lib.rs) assembles a virtual machine. It resolves
configuration, creates the backend, loads a board, coordinates vCPUs and
devices, and owns checkpoint files and the machine debugger. Its `guest-*`
features select boards, boot loaders and checkpoint producers. An excluded
board [reports the feature it needs](../../crates/vm/src/machine/unavailable.rs).
Backends and devices cannot depend on it. The [structural check](../../tools/ci/structure/check.py)
allows only the root package to use it.

[`rax-core`](../../crates/core/src/lib.rs) supplies shared error types,
the wire codec, synchronization, host time and guest clocks.
[`rax-host`](../../crates/host/src/) owns console input, terminal restoration
and the Ctrl+C callback. The VM and x86-64 JIT crash handler use the same
terminal state.
[`rax-digest`](../../crates/digest/src/lib.rs) computes the SHA-256 digests that
checkpoints, storage configurations and recordings persist, and selects a compression
function for the host's instruction set at run time. For messages of 4 MiB or
more it can hash on a [second thread](../../crates/digest/src/overlapped/mod.rs)
while the caller compresses, decodes or reads the same bytes. That thread never
outlives the hashing it was started for.
[`rax-elf`](../../crates/elf/src/lib.rs) decodes ELF headers, program headers,
sections and symbols in either class and byte order. It admits any file it can
decode: machine loaders and `rax-user-core` apply their own rules. Machine
loaders [log damaged metadata](../../crates/vm/src/machine/common/elf/mod.rs) and
load the image, because placing it in memory needs only the program headers.
Neither crate has dependencies.
[`rax-record`](../../crates/record/src/lib.rs) reads and writes
[execution recordings](../specifications/rxt/README.md). It takes instructions,
registers and memory accesses as plain values and knows nothing about CPUs.
`rax-user-cpu` [reports instructions](../../crates/user/cpu/src/recording/mod.rs) to
it, and the personalities report which thread runs and when a process forks. For
machines, each software CPU describes the instruction that it attempts in an
[`AttemptLog`](../../crates/core/src/attempt.rs), and the VM
[passes it on](../../crates/vm/src/runtime/recording/mod.rs). The interpreters of
x86-64, AArch64, AArch32 and RISC-V CPUs can also copy their registers into
[rows of cells](../../crates/core/src/registers.rs), and those of x86-64, AArch64
and RISC-V write the data accesses of a step to an
[`AccessLog`](../../crates/memory/src/log.rs). In machines, these three also tell
where the page of an address is, and when they give up cached translations. A
RISC-V hart uses a changed page table entry without a fence, so the recorder asks
for the page of each of its accesses. What devices store is in the
[journal](../../crates/memory/src/reservations/journal.rs) of the memory, from
which the VM copies it. Whatever else changes the memory of a program, for
example a system call, goes through the
[address space](../../crates/user/core/src/mm/mod.rs) of `rax-user-core`, which
tells the recording.
[`rax-state`](../../crates/state/src/lib.rs) depends only on Serde and owns
register files for all five guest families and the [CPU snapshot](../../crates/state/src/snapshot.rs).
The [software CPU records](../../crates/state/src/x86_64/emulator.rs) include
x87 state, deferred flags and the x86-64 reset values used by the MSR model.
Its Arm modules share system register encodings and feature identification
between the AArch32 and AArch64 views. The AArch64 snapshot includes the
system register bank and pointer authentication configuration.

[`rax-memory`](../../crates/memory/src/lib.rs) uses core synchronization
and errors. It implements atomic RAM access, code page tracking, fixed-width
MMIO transformations, RISC-V atomic operations, reservation tracking and
Windows backing allocation. It [allocates guest RAM](../../crates/memory/src/guest.rs)
and, with its `kvm` feature, registers that RAM with a KVM virtual machine. It
also checks guest memory capacity and computes
the PC RAM ranges on either side of the device window.

[`rax-platform`](../../crates/platform/src/lib.rs) describes the platforms that
backends and machines share. The
[AArch64 virt map](../../crates/platform/src/arm_virt.rs) defines PL011
and GICv3 placement for device-tree construction, software MMIO and
checkpoint validation. The crate also writes flattened device
trees and the PC's ACPI and MP tables. KVM and the VM publish the same tables
with the interrupt controller identity each one reports. The crate depends
only on `rax-core` and guest memory, and constructs no devices.

[`rax-config`](../../crates/config/src/lib.rs) defines machine and board
selectors, the saved configuration and storage attachments. It uses the device crate's
block-image implementation to open and verify attached media. The root
package enables `rax-config/cli` for command-line values. `rax-vm` resolves TOML,
CLI and checkpoint precedence in its [config module](../../crates/vm/src/config/).

[`rax-observability`](../../crates/observability/src/) consumes
[guest access records](../../crates/memory/src/access.rs) directly from
`rax-memory`. CPU and VM callers share the same trace writer and profiling
counters. Until profiling starts, instruction completion clears pending
memory counts without updating latency statistics. The contracts crate re-exports `MemAccess` and `MemRecord`.

[`rax-contracts`](../../crates/contracts/src/lib.rs) owns the [VM](../../crates/contracts/src/vm.rs)
and [vCPU](../../crates/contracts/src/vcpu.rs) traits, board commands, vCPU exits,
power requests and checkpoint I/O replies. Its
[backend records](../../crates/contracts/src/backend_context/) pair an opaque
payload with a stable producer identifier. The [checkpoint boundary](../../crates/contracts/src/boundary.rs) borrows
the producing backend's private exclusion lock for the lifetime of the lease.
KVM and HVF verify lock identity before using the boundary. The shared [context table](../../crates/contracts/src/backend_context/table.rs)
validates record counts, lengths and ordering. Each HVF module checks its
native size limit against that table at compile time. The
[retirement loop](../../crates/contracts/src/retirement.rs) takes a step
function and a counter reader, so it can publish completed work to the guest
clock without depending on a backend. The [budget adapter](../../crates/contracts/src/budget/mod.rs) checks stepping
support before entering the loop for a nonzero budget. Root tests enable
`rax-contracts/test-instrumentation` to observe bounded native execution.

[`rax-checkpoint`](../../crates/checkpoint/src/lib.rs) freezes the memory domain
and locks the bound controllers for one stopped VM. CPU backends prepare
publication permits against that scope. Hexagon threads reuse the first detached
core in the scope and check their own records against it before publication.
The VM owns the sequence of capture, validation and commit.

The [capture token](../../crates/checkpoint/src/capture.rs) keeps the owner's
identity and source witness private. S5L8900 checks both before attaching a
prepared NAND image to a CPU record. The [CPU record](../../crates/state/src/snapshot.rs)
pairs architectural state with its emulator projection. The VM orders the
records and checks them against the base snapshot.

CPU backends can resolve [immutable resources](../../crates/checkpoint/src/resources/mod.rs)
without a compression library. `rax-vm` enables `rax-checkpoint/compression`
for Zstandard framing and bounded decompression. Run
`cargo test -p rax-checkpoint --features compression` to include wire-format tests.

[`rax-devices-core`](../../crates/devices/core/src/) owns buses, PCI routing,
raw block images and fixed-width device checkpoint encoding. It uses
`rax-memory` for fallback RAM transactions. Configuration imports the block
image API directly.

[`rax-devices`](../../crates/devices/src/lib.rs) owns [device models](devices.md). The machine and VM depend on
these models and own their wiring and checkpoint coordination. The shared
[GICv3 controller](../../crates/devices/arm/src/gic/) lives in
`rax-devices-arm` so Arm execution can use its CPU interface independently
of the platform buses. Checkpoints use this controller and the
[S3C64xx UART](../../crates/devices/arm/src/s3c64xx.rs) directly.
The [PC devices](../../crates/devices/pc/src/) provide the local APIC,
I/O APIC and HPET. The vCPU contracts import these devices, the Arm
controllers and the [PL011](../../crates/devices/arm/src/pl011.rs) directly.
`rax-devices` re-exports them through the existing public paths.

The [x86-64 model](../../crates/isa/x86_64/model/src/lib.rs) evaluates
register and descriptor operations for both direct execution and SMIR.
SSE and VEX share one implementation of reciprocal and reciprocal square
root estimates. Native replay uses the same MXCSR control word. On hosts
other than x86-64, direct execution retains its floating-point division and
square-root fallback.
[Host arithmetic](../../crates/isa/x86_64/model/src/simd/ordinary/mod.rs) on
operands and results that are zero or normal serves direct execution of the
instructions that use MXCSR.
The CPU retains operand fetches, fault delivery and state commits. Shared
operation and memory widths live in [rax-core](../../crates/core/src/width.rs).

The [read-only x86 page walker](../../crates/isa/x86_64/model/src/inspection.rs)
serves HVF exit inspection and the debugger. The `debug` feature on
`rax-contracts` enables the stopped CPU address-space view and its dependency
on the x86-64 model. The VM supplies physical memory reads.

The [x86-64 decoder](../../crates/isa/x86_64/src/decode/) supplies the
same prefix state and LOCK checks to the CPU and the stateless instruction
metadata API. The [CPU](../../crates/isa/x86_64/src/cpu/) fetches instructions,
resolves effective addresses and implements the shared vCPU contract.
The [MMU](../../crates/isa/x86_64/src/memory/) translates addresses and
routes accesses to RAM or devices. The `smir-jit` feature enables native execution.
[Packed operations](../../crates/isa/x86_64/src/simd/) select host intrinsics
or a scalar implementation for each instruction family.

The [Arm model](../../crates/isa/arm/model/src/lib.rs) defines shared
profiles, memory interfaces, A64, A32 and Thumb decoders, AArch32 arithmetic,
Jazelle and XScale register state and checkpoint validation, AArch64
[control register bits](../../crates/isa/arm/model/src/aarch64/control.rs),
PSTATE validation and pointer authentication effects. CPU execution
and SMIR both use these definitions. The
[floating-point registers](../../crates/isa/arm/model/src/common/vfp.rs) that
AArch32 and Cortex-M share are there too, so neither profile imports the other. The root enables the model's `cli`
feature for argument parsing. The model alone builds without Clap.

[`rax-backend`](../../crates/backend/src/lib.rs) defines the `Backend` trait and
the [software VM](../../crates/backend/src/emulator/mod.rs). It selects a CPU and
board from an explicit request, `RAX_MACHINE` or the saved CPU records. Its
`guest-x86_64`, `guest-arm`, `guest-riscv` and `guest-hexagon` features each link
one CPU implementation. Creating a VM for any other guest returns a configuration
error that names the missing feature. Types with
[no values](../../crates/backend/src/emulator/excluded/mod.rs) replace the CPUs of
excluded guests, so callers keep one interface in every build. The `kvm`
feature enables `guest-x86_64` and adds the
[Linux x86-64 backend](../../crates/backend/src/kvm/x86_64/mod.rs). KVM and HVF
both read the [XSAVE layout](../../crates/backend/src/checkpoint/xsave/mod.rs)
kept outside either backend. For checkpoint restore, the VM lends KVM its saved
records and the public state they must match, so the backend never sees a
complete snapshot. The [HVF module](../../crates/backend/src/hvf/mod.rs) keeps
checkpoint records, power state and I/O planning available on every host. The
`hvf` feature adds the `native` modules on macOS. `rax-vm` creates the backend
that `VmConfig` selects.

[`rax-backend-emulator`](../../crates/backend/emulator/src/lib.rs) adapts
software CPUs to `VCpu`. Its `guest-arm` feature includes the
[AArch64 adapter](../../crates/backend/emulator/src/arm/aarch64/) and its checkpoint
contexts, which use the shared GICv3 state. It re-exports the AArch32 and
Cortex-M adapters of `rax-isa-arm`. The [board runtimes](../../crates/backend/emulator/src/arm/boards/)
combine the AArch32 CPU with ARM926, S3C64xx or S5L8900 devices. The
ARM926 runtime also accepts devices from an external `PlatformFactory`. Image
loaders and board selection stay with the machine. The AArch64 adapter owns PSCI, cluster
state and timer validation. `rax-vm` supplies the CPU records, clock and
cluster state from its snapshot. Root tests enable `test-instrumentation`
for legacy checkpoint fixtures and native execution counts.
The `guest-ebpf` feature includes the eBPF and
SBPF adapter. The `guest-riscv` feature includes the [RISC-V adapter](../../crates/backend/emulator/src/riscv/),
its shared interrupt controllers, SBI handling and the
[GSC board runtime](../../crates/backend/emulator/src/riscv/boards/gsc/),
whose peripherals take part in instruction execution. The machine keeps the
GSC firmware loader and re-exports the runtime. User-mode adapters take a
[flat translation](../../crates/memory/src/translation.rs) from the process
address space. All three guests are enabled by default for standalone tests.
The root selects them explicitly and retains the `rax::backend::emulator` imports.

[Arm execution](../../crates/isa/arm/src/lib.rs) separates the Cortex-M
processor and exception controller from [AArch32 and Thumb execution](../../crates/isa/arm/src/aarch32/).
The [AArch64 modules](../../crates/isa/arm/src/aarch64/) own execution, stage-1 translation and exception routing.
Both A-profiles group processor state in `cpu/`, instructions in `execute/`,
translation in `memory/` and system registers in `system/`. Their native
execution lives in `jit/`.
Both A-profiles use [shared SIMD helpers](../../crates/isa/arm/src/simd/)
for BF16 conversion, dot products and cryptographic instructions.
The VFP operations use the SMIR rounding modes and shared interpreter
arithmetic directly. The Arm model remains independent of both crates.
The `vcpu` feature adds the [AArch32](../../crates/isa/arm/src/aarch32/adapter/)
and [Cortex-M](../../crates/isa/arm/src/cortex_m/adapter/) implementations of
`VCpu` with their checkpoint contexts. The user-mode crates leave it out, because
they drive the CPUs directly. The software backend supplies the boards. The Arm crate uses the GICv3
interface directly and enables native execution with `smir-jit`. The AArch32
adapter, the 32-bit Arm boards and the user-mode CPU then run hot A32 and Thumb
code with one [region runtime](../../crates/isa/arm/src/aarch32/jit/mod.rs).
Each of them describes its memory and its instruction accounting to it.
The tests of the root package, `rax-vm`, `rax-backend-emulator`,
`rax-user-cpu`, `rax-user-linux` and `rax-user-windows` enable
`rax-isa-arm/test-instrumentation` to prepare counter and identity fixtures and
observe cache lifetimes without exposing cached code.

The [eBPF model](../../crates/isa/ebpf/model/src/lib.rs) supplies instruction
decoding, disassembly, verifier rules, faults, platform bindings and call
semantics to both the [interpreter](../../crates/isa/ebpf/src/lib.rs) and
SMIR. It depends only on `rax-state`. The interpreter adds shared RAM
access. Its `smir` feature implements `EbpfMemory` for flat SMIR memory
and adds the segmented SBPF mapping. The root enables this feature and
re-exports the [software adapter](../../crates/backend/emulator/src/ebpf.rs).
Its `smir-jit` feature adds [native execution](../../crates/isa/ebpf/src/jit/mod.rs),
which compiles programs with the [eBPF lowerers](../../crates/smir/src/lower/cross/ebpf/)
of `rax-smir`. The features of the same name in the root and in
`rax-backend-emulator` forward to it.

The [Hexagon model](../../crates/isa/hexagon/model/src/lib.rs) supplies packet
rules, instruction decoding, floating point, HVX helpers, clocks and the
Monitor and HVM state used by both execution paths. The model depends on the
[Hexagon timers and interrupt controller](../../crates/devices/hexagon/src/lib.rs)
directly. CI checks SMIR, its interpreter, guest models, ISA cores and
checkpoint handling for paths to the general device library, including
optional dependencies. The same check applies to configuration and VM
contracts, including the path from Hexagon through `VCpu`.
The Arm CPUs use [idle and scheduling types](../../crates/core/src/scheduling.rs)
from `rax-core`. Only their `vcpu` adapters import the VM traits.

The [Hexagon CPU](../../crates/isa/hexagon/src/cpu/) and
[direct instruction handlers](../../crates/isa/hexagon/src/execute/semantics/) live
in `rax-isa-hexagon`. The CPU implements `rax_contracts::VCpu` and uses
`rax-checkpoint` for packet restoration. Only `smir-jit` enables its SMIR
dependency. Both execution paths issue packets for multiple threads on the
model's shared processor.

The [RISC-V model](../../crates/isa/riscv/model/src/lib.rs) exposes the
instruction set, privilege levels, traps and arithmetic to the CPU and SMIR.
The [hart](../../crates/isa/riscv/src/cpu/mod.rs) in `rax-isa-riscv`
depends on SMIR only with `smir-jit`. Its checkpoint reader uses bounded
collection decoders from `rax-core`, also used by device snapshots.
The [vector unit](../../crates/isa/riscv/model/src/vector/mod.rs) borrows
register files and memory for a single instruction. The hart supplies its
address translation context. SMIR supplies its own memory callbacks and
publishes partial progress on vector memory faults. The unit takes memory as a
trait object, so both callers share one compiled copy of the vector handlers.
Only loads and stores make the indirect call.

Build and test the SDK separately with `cargo test --locked -p rax-capi`.
Both libraries use the name `rax`. The SDK imports the engine as `rax_engine`.

## Extraction order

[`rax-smir`](../../crates/smir/src/lib.rs) owns functions, blocks, operations,
operands, flags, call targets and traps. The builder retains the original x86
instruction bytes for replay classification and retirement checks.
The [memory interface](../../crates/smir/src/ir/memory/) supports flat and
shared RAM. The [lifting interface](../../crates/smir/src/lift/) reads executable
bytes separately from data accesses. All five guest lifters use the guest
models without linking the direct CPU implementations. The `guest-*` features
of `rax-smir` select the lifters, the lowerers for other hosts and native
admission, and enable `decoder` in the matching model crate. Operand types
from every model remain available because the IR refers to them.
The [optimizer](../../crates/smir/src/optimize/) uses the IR directly. Tests that
also require a CPU or the interpreter live in
[`tests/suites/smir/components/`](../../tests/suites/smir/components/main.rs).
The lifters, optimizer and execution engines share
one definition of each operation's register reads and writes. The package
uses guest models directly and builds without the root CLI or a CPU engine.

[`rax-smir-interpreter`](../../crates/smir/interpreter/src/context/) owns
the execution context and dispatches register accesses by guest architecture.
The [interpreter](../../crates/smir/interpreter/src/interpret/) executes
operations and exposes arithmetic helpers used by direct CPUs and native
runtime code. Tests requiring a full CPU or native lowerer live in
`tests/suites/smir/components/interpret/`. The context builds against guest
models, shared state, core services, Hexagon timers and `rax-smir`. A Hexagon
thread can join a shared Monitor core from the Hexagon model. The CPU's
`HexagonCore` handle converts into that type.
Encoded Hexagon packets need `guest-hexagon` and RISC-V vector instructions
need `guest-riscv`, since both decode the original instruction words. Without
the feature those operations exit as unsupported.
CI rejects every CPU crate below the interpreter, the IR and the lowerers,
including optional dependencies.

The [APX and TBM guards](../../crates/smir/src/ir/ops/x86_feature_guards.rs)
check the SMIR operation and reject encoding hints. Both host emitters and
[native admission](../../crates/smir/src/runtime/admission/) use these checks.
Runtime checks for enabled guest features stay with the host emitters.

Native emitters and the JIT runtime share [guest layouts](../../crates/smir/src/abi/)
and the [lowering interface](../../crates/smir/src/lower/). These contracts,
code buffers, relocations, register allocation and the [x86-64 emitter](../../crates/smir/src/lower/x86_64/)
build without a host JIT. The emitter produces bytes on any host. Native
execution still requires an appropriate host and runtime.

The [x86-64 register file](../../crates/smir/src/abi/x86_64/registers.rs)
defines the offsets used by emitters and the [atomic callback ABI](../../crates/smir/src/abi/x86_64/atomic.rs)
defines the memory helper results. Both build without JIT support.
The [layout tests](../../crates/smir/src/abi/x86_64/tests.rs) check every
register file field against a fixed byte offset.
With `jit`, the [code cache](../../crates/smir/src/runtime/cache.rs)
uses the memory crate's page directory to detect modified code.

The [AArch32 native adapter](../../crates/smir/src/abi/aarch32/mod.rs) transfers
R0-R15 and NZCV through the common Arm register layout. Both hosts use the
same exit flags to distinguish a branch to zero from an ordinary return
and to update CPSR.T on interworking branches. It serves blocks that the
AArch32 and Thumb lifters produce. Regions of a CPU use the separate
[region state](../../crates/smir/src/abi/aarch32/region.rs) with their own
translation and jump tables.

The [AArch64 host lowerer](../../crates/smir/src/lower/aarch64/) takes guest
register and callback offsets from `rax_smir::abi::aarch64::Aarch64GuestRegs`.
The ABI tests compare the offsets with the field layout. The lowerer accepts
a resolved memory ordering strategy. Threads that run guest CPUs declare their
policy and whether they run at the same time with
[`rax_memory::ordering`](../../crates/memory/src/ordering.rs). The x86-64 CPU
reads the resulting order when it starts to run and passes it to the lowerer.
CPU comparisons belong to the root `smir_components` test target. The root package enables
`rax-smir/test-instrumentation` as a development dependency to exercise
specific host feature combinations.

The [Arm guest lowerers](../../crates/smir/src/lower/cross/arm/) share
the x86-64 emitter and native callback conventions with `rax-smir-x86_64`.
The AArch64 helper descriptors live under `abi/aarch64/x86_64.rs`.

Both [RISC-V lowerers](../../crates/smir/src/lower/cross/riscv/) are available
without JIT execution. `engine/` compiles a region for either host, and
`aarch64/` and `x86_64/` hold the assemblers it uses. Field offsets come from the
[shared register file](../../crates/smir/src/abi/riscv/registers.rs).

The root `smir-jit` feature enables `rax-smir/jit` for executable memory,
[x86-64 entry and vector wrappers](../../crates/smir/src/runtime/x86_64/),
[Arm and x86-64 guest admission](../../crates/smir/src/runtime/admission/) and
[AArch64 entry points](../../crates/smir/src/runtime/aarch64/mod.rs).
Both hosts use the [x86-64 flag and operand checks](../../crates/smir/src/runtime/admission/x86_64/).
The root also enables `rax-smir-interpreter/jit` for the
[callbacks](../../crates/smir/interpreter/src/runtime/) that evaluate
pointer authentication, floating-point and SIMD operations.
[`rax-smir-x86_64`](../../crates/smir/x86_64/) owns host lowering and
[admission](../../crates/smir/x86_64/src/admission/) for x86-64.
Admission checks are grouped by encoding (`evex/`, `vex/`, `legacy/`) and by
purpose (`scalar/`, `vector/`, `clobber/`, `replay/`). The
[lowerer](../../crates/smir/x86_64/src/lower/) uses the same encoding groups
and adds `system/` and `state_backed/`. Tests follow the groups they check.
Admission decodes the original guest instructions, so the crate's `smir-jit`
feature enables the x86-64 lifter. Only the x86-64 CPU selects that feature.
It uses the interpreter for AVX10, 3DNow! and random instruction helpers.
The [JIT lowerer](../../crates/smir/x86_64/src/lower/jit/) groups native
exits, fault handling and guest memory operations by instruction family.
SMIR owns the mapping lifetime, cache maintenance and [guest entry points](../../crates/smir/src/runtime/entry/mod.rs).
The root runtime re-exports `ExecMem` for existing callers.
The [Hexagon ABI](../../crates/smir/src/abi/hexagon/) fixes the packet frame
cells that hold registers, status and requests, and transfers guest registers.
The [packet lowerer](../../crates/smir/src/lower/cross/hexagon/) allocates the
remaining cells for each packet, because their number depends on its operations.
Its `region/` module compiles several packets with their branches and hardware
loops. The [Hexagon CPU](../../crates/isa/hexagon/src/jit/) selects those
packets and decides when a region may run. In its `regions/` module, `space`
keeps the address spaces of the guest, `code` the comparison with guest
memory, and `group` the turns of the threads in one core.

[`rax-oracle`](../../crates/oracle/src/lib.rs) decodes and lifts supplied
bytes and serializes the result as JSON. Seeded analysis evaluates the lifted
operations with the SMIR interpreter. It uses the guest models directly and
cannot link a CPU engine. Its `guest-*` features select which guests it can
decode. `missing_guest_feature` names the feature a request needs when the
build excludes that guest. The root exposes it as `rax::oracle` and
`rax::isa_oracle`. Run `cargo test -p rax-oracle` for its unit tests and
`cargo test -p rax --test isa_oracle` for the public interface.

[User-mode core](../../crates/user/core/src/lib.rs) parses executable images and
owns guest address spaces, page tables, frame arenas and mapping sources.
It supplies host services, descriptor readiness and scheduling
to the process personalities. It defines the guest ISA and owns the
[supplied filesystem](../../crates/user/core/src/supplied_fs/mod.rs), including
immutable entries, selected host roots and writable session workspaces.

[Darwin](../../crates/user/darwin/src/lib.rs) owns Mach-O process loading,
BSD and Mach calls, guest threads and debugging. It selects the Arm and x86
CPU adapters. CI rejects dependencies between personalities, including
optional ones. Neither the core nor the CPU adapters may import a personality.
[Linux](../../crates/user/linux/src/lib.rs) selects Arm, x86 and RISC-V
adapters. Its [memory subsystem](../../crates/user/linux/src/memory/)
owns the worker lease and memory owner protocol.
Linux and Darwin check the same worker counter before a host fork.

[Windows](../../crates/user/windows/src/lib.rs) uses the Arm and x86 CPU
adapters. It owns PE loading, DLL services, process scheduling, registry
state and exception delivery. Run `cargo test -p rax-user-windows --lib`
to exercise this personality independently.

Personality tests locate repository fixtures with
`rax_user_core::repository_root!()`, a string literal accepted by
`include_bytes!`, `include_str!` and `concat!`. The `test-instrumentation`
feature of [`rax-user-core`](../../crates/user/core/src/lib.rs) provides it.
Do not derive the root from `CARGO_MANIFEST_DIR` in these crates.

[Process CPU adapters](../../crates/user/cpu/src/lib.rs) report architectural
exits to the OS personalities. The `guest-arm`, `guest-riscv` and
`guest-x86_64` features select the corresponding CPU crates. Both Arm
execution states share one selector. The storage interfaces live in
`rax_user_cpu::memory` so non-Arm builds can use custom backing without
linking the Arm CPU. The same crate owns the [GDB server, target trait,
target descriptions and register codecs](../../crates/user/cpu/src/debug/).
Each personality implements the trait beside its process state. The root
package re-exports the server.

The following boundaries guide extraction. See the [source map](../../src/README.md)
for current locations and the [migration record](../development/repository-migration.md)
for verification.

| Owner | Responsibility and allowed dependencies |
|---|---|
| Core, state and memory | Portable primitives, stable architectural records and memory access. Keep runtime handles out of serialized values. |
| Devices and platform | Buses, controllers, address maps and shared firmware descriptions. Machines construct and connect them. |
| Contracts | Backend, VM and vCPU traits, exits, budgets and checkpoint views over lower-level records. |
| Family models | Decode and shared architectural operations for x86-64, Arm, RISC-V, Hexagon and eBPF/SBPF. Each model is independent of CPU execution loops. |
| SMIR | Lift, interpret, optimize and lower using family models and shared primitives. Keep guest ABI and host code generation separate. |
| ISA engines | Concrete CPUs and CPU-local JIT integration using their own model, SMIR and execution contracts. |
| Backend and VM | Backends implement execution. The VM owns configuration, machine assembly, runtime coordination and restoration. |
| Oracle | Static analysis using selected decoders and SMIR. |
| User mode | Shared image, memory and CPU adapters support independent Linux, Darwin and Windows packages. |
| Root facade | Compose packages, expose stable imports and host the CLI. Dependencies point from the facade into the engine. |

The [C process worker](../../capi/src/process/runtime.rs) dispatches through
a shared process interface. Each enabled personality supplies its own
context operations, status conversion and process metadata. Disabled OS
packages are absent from an isolated SDK build.

For [selective builds](../reference/build-features.md), select the root
library with `-p rax --lib`. The workspace default members deliberately
include every engine for development and testing.

Add extracted engine packages to both workspace membership and default
membership. Keep shared dependency versions in the root manifest and choose
optional capabilities at their consuming packages. Check isolated builds with
`-p` to detect features supplied by unrelated workspace members.
Set `[lints] workspace = true` in each new manifest. The root manifest defines
the shared Rust and Clippy levels, so a move between packages cannot change
which lints apply.

## Placement

Use `lib.rs` for the package surface and `mod.rs` for directories with children.
A `<module>.rs` file cannot sit beside a `<module>/` directory. Only the root
source of an integration test may, because `Cargo.toml` names it by path.
Group implementation files by architectural operation or subsystem. Prefer
`jit/admission/memory.rs` over repeating the parent names in a filename. The
structural check rejects three files named `jit_*.rs` beside `jit/`, and new
files with generic names such as `misc.rs`, `extra.rs` or `part2.rs`.
Use ordinary module declarations for new code. Keep the Arm profiles separate
and share decode and system definitions within the family.

Keep unit tests with the implementation and cross-component tests under
[`tests/suites`](../../tests/README.md). Preserve external aliases at the
facade and import the defining modules internally. A move alone does not
require splitting legacy source. Split the affected semantic group when
changing oversized implementations as described in [AGENTS.md](../../AGENTS.md).

A crate may re-export the shared definitions that its own interface uses. Engine
crates that already depend on it may import these through it:

| Crate | Re-exported definitions |
|---|---|
| `rax-config` | `kinds::{Aarch32Isa, ArchKind, Endianness, HexagonIsa, ThreadingMode}`, which the machine configuration holds |
| `rax-contracts` | `MemAccess`, `MemRecord`, `ClockIdle` and `DEFAULT_HOST_SLICE`, which belong to the `VCpu` trait and its callers |
| `rax-devices` | The buses, PCI, block images, and the Arm, PC and Hexagon controllers and timers of the other device crates |
| `rax-devices-core` | `bus::{MmioRmwOp, MmioShift}`, which belong to the `MmioDevice` trait |
| `rax-isa-arm` | `aarch32::{profile, jazelle, xscale}` and `aarch64::sysregs` |
| `rax-isa-ebpf` | `EbpfConfig` |
| `rax-isa-riscv` | `memory`, `Isa`, `Xlen`, `cpu::VLENB`, and the configuration, privilege, trap and exit types |
| `rax-isa-x86_64` | `flags` |
| `rax-model-arm` | `common::sysreg` |
| `rax-smir` | `ir::types::{MemWidth, OpWidth, Endian}` in SMIR adapters, which use them with other IR types |
| `rax-user-cpu` | `Isa`, which selects its adapters |

Import everything else from the crate that defines it, including the GICv3
controller from the device crates and pointer authentication state from
`rax-state`. Other re-exports keep a former path for users of the crates.
Register such a path in [`aliases.toml`](../../tools/ci/structure/aliases.toml)
when a move leaves it behind. The structural check then rejects it in every
source below `crates/`. The check does not see an alias that a macro names or
that is reached through an ordinary re-export of its crate or parent module.

The [structural check](../development/repository-migration.md#structural-checks)
verifies default membership and rejects direct dependencies from engine
packages to either facade, or from SMIR, the oracle and guest models to ISA engines.
It checks declared dependencies even when their features are disabled. It also
requires CI to run each integration target or record why not, and requires
workflow path filters on `src/**` to include `crates/**`.
